//! Router assembly and the shared handler state: every endpoint module
//! registers its routes here, and [`serve`] runs the assembled app on the
//! pre-bound listener until a drain ends or the runtime shuts down.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;

use super::generate_body_hook::GenerateBodyHook;
use super::generate_hook::GenerateHook;
use super::{
    anthropic, auth, connections, corpus, hicache, info, listener_routes, loads, metrics,
    native_api, ollama, openai, parsers, pre_generate, request_decompression, responses, tls,
    weights, wrappers,
};
use crate::HttpLayer;
use crate::api_server::core::{DrainEnd, FLUSH_INTERVAL};
use crate::api_server::disaggregation::bootstrap as pd_bootstrap;
use crate::api_server::handlers::{
    BeamTemplateSupport, CoreHandle, HiCacheManager, VlmWarmup, VlmWarmupPrompt,
};
use crate::api_server::log;
use crate::message::config::{PlaintextListenerRoutes, ServerArgs};
use crate::message::multimodal::MmItem;
use crate::message::request::GenerationPolicy;
use crate::utils::environ;

const MAX_SCHEMA_CACHE_ENTRIES: usize = 1024;

type SchemaValidatorFn = dyn Fn(&str) -> Result<bool, String> + Send + Sync;

/// Per-server tool-schema validator backed by Python's `Draft202012Validator`,
/// with a bounded `blake3` digest cache so repeated schemas skip the GIL and
/// blocking pool while never caching internal validator failures.
pub(crate) struct SchemaValidator {
    check: Box<SchemaValidatorFn>,
    cache: std::sync::Mutex<std::collections::HashMap<[u8; 32], bool>>,
}

impl std::fmt::Debug for SchemaValidator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchemaValidator").finish_non_exhaustive()
    }
}

impl SchemaValidator {
    pub(crate) fn new(
        check: impl Fn(&str) -> Result<bool, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            check: Box::new(check),
            cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    pub(crate) fn check_cached(&self, schema: &serde_json::Value) -> Option<bool> {
        let raw = serde_json::to_string(schema).ok()?;
        let digest = *blake3::hash(raw.as_bytes()).as_bytes();
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&digest)
            .copied()
    }

    pub(crate) fn validate_blocking(&self, schema: &serde_json::Value) -> Result<bool, String> {
        let Ok(raw) = serde_json::to_string(schema) else {
            return Ok(false);
        };
        let digest = *blake3::hash(raw.as_bytes()).as_bytes();
        if let Some(valid) = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&digest)
            .copied()
        {
            return Ok(valid);
        }
        let valid = (self.check)(&raw)?;
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= MAX_SCHEMA_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(digest, valid);
        Ok(valid)
    }
}

/// HTTP adapter state: the shared core capability, immutable server
/// configuration needed for HTTP request preparation, and the chat formatter.
///
/// axum clones the router state into **every** request, so it is mounted as
/// `Arc<AppState>` — one refcount bump per request instead of cloning the
/// core handle and chat formatter. Deliberately not `Clone`, so it
/// can only be shared through that `Arc`.
pub(super) struct AppState {
    pub(super) core: CoreHandle,
    pub(super) server_args: Arc<ServerArgs>,
    pub(super) generation_policy: GenerationPolicy,
    pub(super) chat_formatter: Option<openai::ChatFormatter>,
    pub(super) generate_hook: Option<Arc<dyn GenerateHook>>,
    pub(super) generate_body_hook: Option<Arc<dyn GenerateBodyHook>>,
    /// The processor's chat layer, tried before the Dynamo-typed chat handler.
    pub(super) openai_chat: Option<openai::OpenAiChat>,
    pub(super) schema_validator: Option<Arc<SchemaValidator>>,
    pub(super) beam_thinking_closers: BeamTemplateSupport,
}

impl AppState {
    pub(super) fn beam_thinking_closers(&self) -> sglang_processor::BeamThinkingClosers {
        self.beam_thinking_closers.closers()
    }
    pub(super) fn check_tool_schema_cached(&self, schema: &serde_json::Value) -> Option<bool> {
        if sglang_processor::schema_is_server_fast_path(schema) {
            return Some(true);
        }
        match &self.schema_validator {
            Some(validator) => validator.check_cached(schema),
            None => Some(sglang_processor::is_valid_tool_schema(schema)),
        }
    }

    pub(super) fn validate_tool_schema_blocking(
        &self,
        schema: &serde_json::Value,
    ) -> Result<bool, String> {
        if sglang_processor::schema_is_server_fast_path(schema) {
            return Ok(true);
        }
        match &self.schema_validator {
            Some(validator) => validator.validate_blocking(schema),
            None => Ok(sglang_processor::is_valid_tool_schema(schema)),
        }
    }
}

/// Every listener warms its own rank, as Python's `_execute_server_warmup`
/// warms the server, and health stays 503 until the warmup settles. A VLM's
/// warmup (`vlm`, see [`vlm_warmup`]) generates from its image. A failed
/// or timed-out warmup takes the server down as Python's does: the error goes
/// to `startup_failure`, which `Server.wait_fatal_failure` hands to the
/// launching process. Python's PD exception holds here too: a warmup the
/// scheduler answers with an error (Python: a non-200 status) leaves the
/// server up, and the health probe decides whether it serves.
///
/// Once warm (or with the warmup skipped, or past the PD exception), the
/// scheduler ranks freeze their garbage collectors, as after Python's
/// post-warmup `/freeze_gc`: the objects startup allocated then stay out of
/// every later full collection. Python runs `--warmups` before its startup
/// warmup, so this waits for them first (see
/// [`CoreHandle::custom_warmups_finished`]); its timeout starts after them.
async fn startup_warmup(
    core: CoreHandle,
    server_args: Arc<ServerArgs>,
    vlm: Option<Result<VlmWarmup, String>>,
    timeout: Duration,
    startup_failure: flume::Sender<String>,
) {
    core.custom_warmups_finished().await;
    if !core.is_ready() {
        // A warmup prompt the chat template cannot render fails the startup,
        // P/D included: the server is misconfigured.
        let error = match vlm.transpose() {
            Err(e) => Some(e),
            Ok(vlm) => match tokio::time::timeout(
                timeout,
                core.warm_up(server_args.skip_tokenizer_init, vlm),
            )
            .await
            {
                Ok(Ok(())) => {
                    core.mark_ready();
                    tracing::info!("The server is fired up and ready to roll!");
                    None
                }
                Ok(Err(e)) if server_args.is_disaggregation() => {
                    tracing::info!(
                        "Disaggregation warmup failed (mode={:?}), error: {e}",
                        server_args.disaggregation_mode
                    );
                    core.mark_ready();
                    None
                }
                Ok(Err(e)) => Some(e.to_string()),
                Err(_) => Some(format!("timed out after {timeout:?}")),
            },
        };
        if let Some(error) = error {
            tracing::error!("Initialization failed. warmup error: {error}");
            let _ = startup_failure.try_send(format!("startup warmup failed: {error}"));
            return;
        }
    }
    if let Err(e) = core.freeze_gc(server_args.gc_threshold.clone()).await {
        tracing::error!(error = %e, "post-warmup freeze_gc failed");
    }
}

/// The startup warmup of a VLM, for which the launcher sends its image
/// (`vlm_warmup_image_base64`): the prompt is the one the launcher rendered,
/// or the served chat template's rendering of Python's warmup message.
fn vlm_warmup(
    server_args: &ServerArgs,
    chat_formatter: Option<&openai::ChatFormatter>,
) -> Option<Result<VlmWarmup, String>> {
    let image = server_args.vlm_warmup_image_base64.as_ref()?;
    let image_url = format!("data:image/png;base64,{image}");
    let prompt = match &server_args.vlm_warmup_prompt {
        Some(prompt) => Ok(VlmWarmupPrompt::Text(prompt.clone())),
        None => chat_formatter
            .ok_or_else(|| "this model has no usable chat template".to_string())
            .and_then(|formatter| {
                let request = serde_json::from_value(serde_json::json!({
                    "model": server_args.served_model_name,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": "Describe the image."},
                        ],
                    }],
                }))
                .map_err(|e| e.to_string())?;
                openai::render_chat_prompt(
                    formatter,
                    &request,
                    &server_args.default_chat_template_kwargs,
                )
            })
            .map(|rendered| VlmWarmupPrompt::Rendered(Box::new(rendered))),
    };
    Some(prompt.map(|prompt| VlmWarmup {
        prompt,
        image: MmItem::Source(image_url),
    }))
}

/// Python's warmup request timeout: `SGLANG_WARMUP_TIMEOUT` seconds when
/// positive, else 1800 s in PD mode and 600 s otherwise.
fn warmup_timeout(configured_secs: f64, is_disaggregation: bool) -> Duration {
    match configured_secs {
        secs if secs > 0.0 && secs.is_finite() => Duration::from_secs_f64(secs),
        _ if is_disaggregation => Duration::from_secs(1800),
        _ => Duration::from_secs(600),
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn serve(
    listener: std::net::TcpListener,
    // The `--ssl-port` listener and its TLS configuration (`tls::server_config`).
    tls: Option<(std::net::TcpListener, Arc<rustls::ServerConfig>)>,
    core: CoreHandle,
    server_args: Arc<ServerArgs>,
    // Whether this listener serves the node's `/metrics`.
    metrics_listener: bool,
    http_layer: Option<HttpLayer>,
    generate_hook: Option<Arc<dyn GenerateHook>>,
    generate_body_hook: Option<Arc<dyn GenerateBodyHook>>,
    // Whether native `/generate` keeps the bodies the MM processor asks for.
    keep_received_body: bool,
    // The runtime's shutdown signal, shared with every worker stage: it fires
    // (disconnects) when `Runtime::request_shutdown` drops the sender, at
    // which point `serve` stops accepting and its in-flight handlers are
    // aborted with the api runtime. A graceful drain
    // (`CoreHandle::begin_drain`) instead returns once its requests finished.
    shutdown: flume::Receiver<()>,
    // Where a failed startup warmup reports (see `startup_warmup`).
    startup_failure: flume::Sender<String>,
    hicache_manager: Arc<HiCacheManager>,
    tokenizer: Option<Arc<sglang_processor::DynamoTokenizer>>,
    schema_validator: Option<Arc<SchemaValidator>>,
    beam_thinking_closers: BeamTemplateSupport,
) {
    let chat_formatter = openai::load_chat_support(&server_args);
    let drain = core.clone();
    // Legacy conversation templates add stop strings `lower_chat` never sees;
    // they stay on the typed handler.
    let openai_chat = chat_formatter
        .as_ref()
        .filter(|formatter| formatter.supports_openai_lowering())
        .zip(tokenizer)
        .map(|(formatter, tokenizer)| {
            openai::OpenAiChat::new(
                &server_args,
                formatter,
                tokenizer,
                beam_thinking_closers.closers(),
            )
        });
    let generation_policy = GenerationPolicy::from(server_args.as_ref());
    let state = Arc::new(AppState {
        core,
        server_args: server_args.clone(),
        generation_policy,
        chat_formatter,
        generate_hook,
        generate_body_hook,
        openai_chat,
        schema_validator,
        beam_thinking_closers,
    });
    // Cancelled with the api runtime on shutdown.
    tokio::spawn(startup_warmup(
        state.core.clone(),
        server_args.clone(),
        vlm_warmup(&server_args, state.chat_formatter.as_ref()),
        warmup_timeout(
            environ::env_f64("SGLANG_WARMUP_TIMEOUT", -1.0),
            server_args.is_disaggregation(),
        ),
        startup_failure,
    ));

    // Each endpoint module registers its own routes and merges here.
    let mut router = Router::new()
        .merge(info::routes())
        .merge(weights::routes())
        .merge(parsers::routes())
        .merge(corpus::routes())
        .merge(loads::routes())
        .merge(native_api::routes())
        .merge(openai::routes())
        .merge(ollama::routes())
        .merge(anthropic::routes())
        .merge(responses::routes());
    if server_args.metrics.is_some() && metrics_listener {
        router = router.merge(metrics::routes());
    }
    // Keep this frontend's metrics files current for the directory's other
    // readers (the node's metrics listener, when this is a DP rank's offset
    // listener); stops with the runtime.
    if let Some(frontend) = state.core.metrics().cloned() {
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(FLUSH_INTERVAL);
            loop {
                interval.tick().await;
                let frontend = frontend.clone();
                let _ = tokio::task::spawn_blocking(move || frontend.flush_or_warn()).await;
            }
        });
    }
    // `--enable-ssl-refresh`: the TLS certificate reloads loaded before this
    // runtime existed run on it from now on; they stop with the runtime.
    if server_args.tls.as_ref().is_some_and(|tls| tls.refresh) {
        tls::start_pending_reloads();
    }

    // No body limit, matching the Python server.
    let core = state.core.clone();
    let processing = super::multimodal_processing::MultimodalProcessing(state.clone());
    let responses_state = state.clone();
    let mut app = router
        .with_state(state)
        .merge(hicache::routes(hicache_manager))
        .layer(axum::extract::DefaultBodyLimit::disable());
    if let Some(http_layer) = http_layer {
        app = pre_generate::apply(app, &http_layer, core.clone(), processing);
    }
    // Outside the embedding package's layers, so they read decompressed bodies.
    app = request_decompression::apply(app, &server_args);
    if keep_received_body {
        app = request_decompression::keep_received_bodies(app, core);
    }
    // Python's generation wrappers (`/vertex_generate`, `/invocations`)
    // rewrite the request and send it back through everything above, so a
    // wrapped generate is relayed and parsed like a direct one.
    app = wrappers::apply(app);
    // `POST /v1/responses` plans a chat request and sends it back through
    // the chat route, so the served model's own chat path answers it.
    app = responses::mount(app, responses_state);
    // Outside the extension layer, so its routes are keyed too. The bootstrap
    // registry below stays open, as Python serves it on its own server. Auth
    // runs before decompression, so an unauthenticated body is never inflated.
    app = auth::apply(app, &server_args.api_keys);

    // Prefill-only KV bootstrap registry. Merged AFTER `with_state` — its
    // router carries its own Arc<Registry> state, so it cannot merge into the
    // Router<Arc<AppState>> above — and before `log::apply`, so bootstrap traffic
    // shows in the access log.
    if server_args.enable_pd_bootstrap() {
        let (routes, sweeper) = pd_bootstrap::router_and_sweeper();
        tokio::spawn(sweeper); // cancelled with the runtime on shutdown
        app = app.merge(routes);
        tracing::info!("PD KV bootstrap registry mounted on the api listener");
    }
    app = auth::guard_fallback(app, &server_args.api_keys);

    // The listeners were already bound synchronously in `runtime::start` (so a
    // port conflict fails startup); adopt them into the tokio reactor here.
    let listener = match tokio::net::TcpListener::from_std(listener) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!(error = %e, "failed to adopt pre-bound listener");
            return;
        }
    };
    let tls = match tls
        .map(|(listener, config)| {
            tokio::net::TcpListener::from_std(listener)
                .map(|listener| (listener, tokio_rustls::TlsAcceptor::from(config)))
        })
        .transpose()
    {
        Ok(tls) => tls,
        Err(e) => {
            tracing::error!(error = %e, "failed to adopt the pre-bound TLS listener");
            return;
        }
    };
    if server_args.plaintext_listener_routes == PlaintextListenerRoutes::Probe {
        // `ServerArgs::validate` refuses probe mode without the TLS listener;
        // serve nothing rather than an unrestricted plaintext listener.
        let tls_addr = tls.as_ref().map(|(listener, _)| listener.local_addr());
        let Some(Ok(tls_addr)) = tls_addr else {
            tracing::error!(
                ?tls_addr,
                "probe-only plaintext listener without a TLS listener"
            );
            return;
        };
        app = listener_routes::apply(app, tls_addr.port(), server_args.enable_pd_bootstrap());
    }

    // Apply logging and access log middleware.
    let app = log::apply(app, &server_args);

    if let Some(http2) = &server_args.http2 {
        tracing::info!(
            max_concurrent_streams = http2.max_concurrent_streams,
            initial_connection_window_size = http2.initial_connection_window_size,
            "HTTP/2 (h2c) enabled on the HTTP listener, beside HTTP/1.1"
        );
    }
    // Once a drain ends, stop accepting, let the requests still on open
    // connections finish (the last bytes of the drained responses, or one
    // that raced the close), close idle keep-alive connections, and return.
    let drained = |name: &'static str| {
        let core = drain.clone();
        async move {
            if core.drain_ended().await == DrainEnd::Drained {
                tracing::info!("drain: no request left in flight; closing the {name} listener");
            }
        }
    };
    let http2 = server_args.http2.as_ref();
    let plaintext = connections::serve(listener, app.clone(), http2, None, drained("HTTP"));
    let serve = async {
        match tls {
            Some((listener, acceptor)) => {
                let tls = connections::serve(listener, app, http2, Some(acceptor), drained("TLS"));
                tokio::join!(plaintext, tls);
            }
            None => plaintext.await,
        }
    };
    tokio::select! {
        () = serve => {}
        // Dropping `serve` closes the listener without waiting; the requests
        // still in flight end with the api runtime.
        () = drain.drain_close_deadline() => {
            if drain.drain_force_reason().is_none() {
                tracing::warn!(
                    "drain: connections still open past the graceful-close timeout after \
                     the requests drained; closing them"
                );
            }
        }
        _ = shutdown.recv_async() => {
            tracing::info!("shutdown: stopping accepts, aborting in-flight handlers");
        }
    }
    if let Some(reason) = drain.drain_force_reason() {
        // TODO(crash-dump): dump the in-flight requests here, as Python's
        // `dump_requests_before_crash` does on the health-check path, once
        // the Rust server supports `--crash-dump-folder`.
        tracing::error!("{reason}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_server::handlers::{CoreConfig, CoreMetadata};
    use crate::message::config::DisaggregationMode;
    use crate::message::request::RequestKind;
    use crate::message::response::{ChunkEvent, ResponseItem};
    use crate::tokenizer_manager::wiring::TmEvent;

    /// `SGLANG_WARMUP_TIMEOUT` is a float, as Python's `EnvFloat`.
    #[test]
    fn warmup_timeout_reads_python_float_seconds() {
        let configured = environ::parse_f64("3600.0").unwrap();
        assert_eq!(warmup_timeout(configured, false), Duration::from_secs(3600));
        assert_eq!(warmup_timeout(0.5, true), Duration::from_millis(500));
        assert_eq!(warmup_timeout(-1.0, false), Duration::from_secs(600));
        assert_eq!(warmup_timeout(-1.0, true), Duration::from_secs(1800));
    }

    /// A warmup the scheduler never answers times out and is reported, as
    /// Python's request timeout fails its warmup; the server stays unready.
    #[tokio::test]
    async fn timed_out_startup_warmup_is_reported() {
        // Held, so the request is queued but never answered.
        let (intake_tx, _intake_rx) = flume::unbounded();
        let core = CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: false,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                metadata: CoreMetadata::default(),
                metrics: None,
                request_log: None,
                peer_endpoints: Vec::new(),
                generate_validator: None,
                abort_hook: None,
            },
        );
        let (failure_tx, failure_rx) = flume::bounded(1);
        startup_warmup(
            core.clone(),
            Arc::new(ServerArgs::default()),
            None,
            Duration::from_millis(10),
            failure_tx,
        )
        .await;
        assert_eq!(
            failure_rx.try_recv().unwrap(),
            "startup warmup failed: timed out after 10ms"
        );
        assert!(!core.is_ready());
    }

    /// The scheduler ranks freeze their garbage collectors with the
    /// configured thresholds once the warmup generation finishes, or at once
    /// when the warmup is skipped; a failed warmup freezes nothing and is
    /// reported, except in PD mode, where the server stays up and freezes.
    #[tokio::test]
    async fn startup_warmup_freezes_gc_once_warm() {
        for (skip_warmup, warmup_succeeds, pd) in [
            (true, true, false),
            (false, true, false),
            (false, false, false),
            (false, false, true),
        ] {
            let case =
                format!("skip_warmup={skip_warmup} warmup_succeeds={warmup_succeeds} pd={pd}");
            let server_args = Arc::new(ServerArgs {
                gc_threshold: Some(vec![700, 10, 1000]),
                disaggregation_mode: if pd {
                    DisaggregationMode::Prefill
                } else {
                    DisaggregationMode::Null
                },
                ..Default::default()
            });
            let (intake_tx, intake_rx) = flume::unbounded();
            let core = CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: skip_warmup,
                    is_disaggregation: pd,
                    mm_limits: Vec::new(),
                    multimodal: false,
                    metadata: CoreMetadata::from(server_args.as_ref()),
                    metrics: None,
                    request_log: None,
                    peer_endpoints: Vec::new(),
                    generate_validator: None,
                    abort_hook: None,
                },
            );
            let (failure_tx, failure_rx) = flume::bounded(1);
            let warmup = tokio::spawn(startup_warmup(
                core.clone(),
                server_args.clone(),
                None,
                Duration::from_secs(60),
                failure_tx,
            ));
            if !skip_warmup {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("{case}: the warmup generation must come first");
                };
                assert!(admission.try_accept());
                // Hold the reply and let the warmup task run (the test runtime
                // is single-threaded): nothing may be frozen yet.
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                assert!(
                    intake_rx.is_empty(),
                    "{case}: froze GC before the warmup finished"
                );
                if warmup_succeeds {
                    request
                        .sink
                        .try_send(ResponseItem::Done(ChunkEvent::default()))
                        .unwrap();
                }
            }
            if !warmup_succeeds && !pd {
                warmup.await.unwrap();
                assert!(!core.is_ready(), "{case}");
                assert!(intake_rx.is_empty(), "{case}: a failed warmup froze GC");
                assert!(
                    failure_rx.try_recv().is_ok(),
                    "{case}: failure not reported"
                );
                continue;
            }
            let TmEvent::OneWay { control, queued } = intake_rx.recv_async().await.unwrap() else {
                panic!("{case}: expected a one-way control message");
            };
            let header = control.encode().unwrap();
            let header = rmpv::decode::read_value(&mut &header[..]).unwrap();
            assert_eq!(
                header,
                rmpv::Value::Array(vec![
                    "FreezeGCReq".into(),
                    control.rid().into(),
                    rmpv::Value::Nil,
                    rmpv::Value::Array(vec![700.into(), 10.into(), 1000.into()]),
                ]),
                "{case}"
            );
            queued.send(Ok(())).unwrap();
            warmup.await.unwrap();
            assert!(core.is_ready(), "{case}");
            assert!(intake_rx.is_empty(), "{case}: froze GC more than once");
            assert!(failure_rx.is_empty(), "{case}: reported a failure");
        }
    }

    /// The startup warmup waits for Python's `--warmups`, as Python runs them
    /// first: no warmup generation and no GC freeze while they run.
    #[tokio::test]
    async fn startup_warmup_runs_after_custom_warmups() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let core = CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                startup_ready: false,
                is_disaggregation: false,
                mm_limits: Vec::new(),
                multimodal: false,
                metadata: CoreMetadata::default(),
                metrics: None,
                request_log: None,
                peer_endpoints: Vec::new(),
                generate_validator: None,
                abort_hook: None,
                thread_panics: Default::default(),
            },
        );
        core.hold_for_custom_warmups();
        let (failure_tx, failure_rx) = flume::bounded(1);
        let warmup = tokio::spawn(startup_warmup(
            core.clone(),
            Arc::new(ServerArgs::default()),
            None,
            Duration::from_secs(60),
            failure_tx,
        ));
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(intake_rx.is_empty(), "warmed up during the custom warmups");
        assert!(!core.is_ready());

        core.finish_custom_warmups();
        let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap() else {
            panic!("the warmup generation must come first");
        };
        assert!(admission.try_accept());
        request
            .sink
            .try_send(ResponseItem::Done(ChunkEvent::default()))
            .unwrap();
        let TmEvent::OneWay { queued, .. } = intake_rx.recv_async().await.unwrap() else {
            panic!("expected the FreezeGCReq");
        };
        queued.send(Ok(())).unwrap();
        warmup.await.unwrap();
        assert!(core.is_serving());
        assert!(failure_rx.is_empty());
    }

    /// A VLM warms up from its image and the launcher's prompt or, without
    /// one, the served template's rendering of Python's warmup message, with
    /// the fake bootstrap under P/D; with neither, the startup fails, P/D
    /// included.
    #[tokio::test]
    async fn vlm_startup_warmup_generates_from_the_image() {
        let formatter = super::openai::test_utils::checkpoint_formatter(
            &serde_json::json!({}),
            "{% for m in messages %}{% for p in m['content'] %}\
             {% if p['type'] == 'image' %}<image>{% else %}{{ p['text'] }}{% endif %}\
             {% endfor %}{% endfor %}",
        );
        for (prompt, formatter, pd) in [
            (Some("<image>Describe the image."), None, false),
            (None, Some(&formatter), true),
            (None, None, true),
        ] {
            let case = format!("prompt={prompt:?} pd={pd}");
            let server_args = Arc::new(ServerArgs {
                vlm_warmup_image_base64: Some("UE5H".into()),
                vlm_warmup_prompt: prompt.map(str::to_owned),
                disaggregation_mode: if pd {
                    DisaggregationMode::Prefill
                } else {
                    DisaggregationMode::Null
                },
                ..Default::default()
            });
            let (intake_tx, intake_rx) = flume::unbounded();
            let core = CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: false,
                    is_disaggregation: pd,
                    mm_limits: Vec::new(),
                    multimodal: false,
                    metadata: CoreMetadata::from(server_args.as_ref()),
                    metrics: None,
                    request_log: None,
                    peer_endpoints: Vec::new(),
                    generate_validator: None,
                    abort_hook: None,
                },
            );
            let (failure_tx, failure_rx) = flume::bounded(1);
            let warmup = tokio::spawn(startup_warmup(
                core.clone(),
                server_args.clone(),
                vlm_warmup(&server_args, formatter),
                Duration::from_secs(60),
                failure_tx,
            ));
            if prompt.is_none() && formatter.is_none() {
                warmup.await.unwrap();
                assert_eq!(
                    failure_rx.try_recv().unwrap(),
                    "startup warmup failed: this model has no usable chat template"
                );
                assert!(intake_rx.is_empty(), "{case}");
                continue;
            }
            let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
            else {
                panic!("{case}: the warmup generation must come first");
            };
            assert!(admission.try_accept());
            let RequestKind::Generate(generate) = &request.kind else {
                panic!("{case}: expected a generation");
            };
            let mm = generate.mm.as_ref().expect("the warmup image");
            assert_eq!(
                mm.image_data,
                [MmItem::Source("data:image/png;base64,UE5H".into())],
                "{case}"
            );
            match prompt {
                Some(prompt) => assert_eq!(generate.text.as_deref(), Some(prompt), "{case}"),
                None => assert_eq!(
                    generate
                        .chat_prompt
                        .as_ref()
                        .map(|chat| chat.prompt.as_str()),
                    Some("<image>Describe the image."),
                    "{case}"
                ),
            }
            assert_eq!(
                generate.bootstrap_host.as_deref(),
                pd.then_some("2.2.2.2"),
                "{case}"
            );
            request
                .sink
                .try_send(ResponseItem::Done(ChunkEvent::default()))
                .unwrap();
            let TmEvent::OneWay { queued, .. } = intake_rx.recv_async().await.unwrap() else {
                panic!("{case}: expected the FreezeGCReq");
            };
            queued.send(Ok(())).unwrap();
            warmup.await.unwrap();
            assert!(core.is_ready(), "{case}");
        }
    }
}
