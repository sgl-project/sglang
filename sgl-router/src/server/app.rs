// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::server::metrics::{outcome_from_status, RequestLogContext};
use crate::server::routes::chat::max_chat_body_bytes;
use axum::extract::{DefaultBodyLimit, MatchedPath, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::IntoResponse;
use axum::response::Response;
use axum::routing::{any, get, post, MethodRouter};
use axum::Router;
use std::sync::{Arc, OnceLock};
use tower_http::catch_panic::CatchPanicLayer;
use tracing::Instrument;

/// Infra endpoints whose *successful* polls are logged at DEBUG rather than
/// INFO. They are polled constantly — Prometheus scrapes `/metrics`, the kubelet
/// hits `/healthz` + `/readyz` (or their aliases `/health`, `/liveness`,
/// `/readiness`, or the engine's `/health_generate`) every few seconds — so
/// logging every hit at INFO would bury real API traffic. A FAILING probe is
/// the opposite: a pod dropping out of readiness is an incident signal, so it
/// keeps the normal INFO line (see `access_log_and_record`). They are counted
/// in both edge counters either way; filter them by `route` in PromQL.
fn is_infra_path(path: &str) -> bool {
    matches!(
        path,
        "/healthz"
            | "/readyz"
            | "/health"
            | "/liveness"
            | "/readiness"
            | "/health_generate"
            | "/metrics"
    )
}

/// Collapse an HTTP method to a bounded allow-list for use as a metric label.
/// `http::Method` accepts any RFC-7230 extension token, and this middleware runs
/// before axum's method-router rejects an unknown verb with 405 — so the raw
/// method on `requests_total` / `responses_total` would be caller-controlled
/// unbounded-cardinality input. Unknown verbs collapse to `other`. The access
/// log below keeps the real method.
fn normalize_method(method: &axum::http::Method) -> &'static str {
    use axum::http::Method;
    match *method {
        Method::GET => "GET",
        Method::POST => "POST",
        Method::PUT => "PUT",
        Method::DELETE => "DELETE",
        Method::PATCH => "PATCH",
        Method::HEAD => "HEAD",
        Method::OPTIONS => "OPTIONS",
        Method::TRACE => "TRACE",
        Method::CONNECT => "CONNECT",
        _ => "other",
    }
}

/// Router pod identity stamped on every access-log line, so a multi-replica
/// router fleet's aggregated logs show which pod handled each request. Resolved
/// once, lazily, from the environment: `POD_NAME` (a downward-API env var an
/// operator opts into) wins, else `HOSTNAME` (Kubernetes defaults a pod's
/// hostname to its `metadata.name`, which the runtime exposes here), else
/// `"unknown"` (running outside a container with neither set).
static POD_ID: OnceLock<String> = OnceLock::new();

pub(crate) fn pod_id() -> &'static str {
    POD_ID.get_or_init(|| {
        std::env::var("POD_NAME")
            .or_else(|_| std::env::var("HOSTNAME"))
            .unwrap_or_else(|_| "unknown".to_string())
    })
}

/// Outermost middleware: the single access-log and edge-counter site.
///
/// Edge counters: `requests_total{route,method}` at entry (true intake, incl.
/// requests parked/shed/cancelled before dispatch), `responses_total{...,
/// status_code}` on exit (incl. early-exit 400/413/503). Their difference =
/// received-but-not-answered, invisible to post-dispatch `worker_requests_total`.
/// `route` is the matched template (not the raw URI) and `method` a known-verb
/// allow-list, so neither label's cardinality is caller-controlled.
///
///
/// Also the only place that sees every HTTP exchange on every route, so it is
/// where `inflight_http` is taken — the count the termination drain reports on.
/// The guard rides the response body rather than being dropped here: a
/// streaming completion has barely started when this function returns.
/// The access log runs at the same site, which is what lets it cover responses
/// produced before any handler runs (a 413 from the body-limit layer, a 400 from
/// the body extractor when a client drops the connection mid-upload, a
/// `CatchPanicLayer` 500) and handler short-circuits that return via `?` (a
/// body-validation 400, a model-not-found 404) — none of which can reach a
/// handler's own logging. Dispatched requests carry a [`RequestLogContext`]
/// naming the worker, model and outcome; everything else logs those empty.
///
/// Two things it does NOT cover, both by construction:
///   * A client that disconnects before the response head exists. `next.run`
///     never resolves, so nothing after it runs; the request is already counted
///     in `requests_total`, and `requests_total - responses_total` is the only
///     evidence it happened.
///   * The final fate of a stream. The line is emitted when the response HEAD is
///     ready, which for SSE is before a single body byte is pumped — so a stream
///     that dies mid-body is logged `status=200`. The `stream` field marks those
///     lines; `stream_outcome_total` carries their real ending.
async fn access_log_and_record(
    State(ctx): State<Arc<AppContext>>,
    req: Request,
    next: Next,
) -> Response {
    let method = req.method().clone();
    let method_label = normalize_method(&method);
    let path = req.uri().path().to_owned();
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|m| m.as_str().to_owned())
        .unwrap_or_else(|| "unmatched".to_owned());
    let request_id = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_owned();
    let start = std::time::Instant::now();

    ctx.metrics.record_ingress(&route, method_label);
    let inflight = ctx.inflight_http.enter();
    // No span for an infra path: they are polled constantly and would be
    // most of the exported volume.
    let span = if is_infra_path(&path) {
        tracing::Span::none()
    } else {
        crate::server::spans::http_span(&method, &path, &route, req.headers())
    };
    let resp = next.run(req).instrument(span.clone()).await;
    let status = resp.status();
    crate::server::spans::set_response_status(&span, "http.response.status_code", status.as_u16());
    let trace_ids = crate::server::spans::trace_ids(&span);
    let latency_ms = start.elapsed().as_millis() as u64;
    ctx.metrics
        .record_response(&route, method_label, status.as_u16());

    // A healthy probe is noise; a failing one is an incident signal.
    if is_infra_path(&path) && status.is_success() {
        tracing::debug!(
            method = %method,
            path = %path,
            status = status.as_u16(),
            latency_ms,
            "http_request",
        );
    } else {
        // Per-worker fields are present only when a handler dispatched the
        // request and attached them; anything rejected before dispatch logs
        // them empty and falls back to the status for its outcome, which is all
        // the status can say.
        let log_ctx = resp.extensions().get::<RequestLogContext>();
        tracing::info!(
            pod_id = %pod_id(),
            request_id = %request_id,
            method = %method,
            path = %path,
            status = status.as_u16(),
            outcome = log_ctx
                .map(|c| c.outcome)
                .unwrap_or_else(|| outcome_from_status(status.as_u16()))
                .as_str(),
            worker = log_ctx.map(|c| c.worker_url.as_str()).unwrap_or(""),
            engine_rid = log_ctx
                .and_then(|c| c.engine_rid.as_deref())
                .unwrap_or(""),
            model = log_ctx.map(|c| c.model_id.as_str()).unwrap_or(""),
            stream = log_ctx.is_some_and(|c| c.streaming),
            images = log_ctx.map_or(0, |c| c.media.images),
            videos = log_ctx.map_or(0, |c| c.media.videos),
            audios = log_ctx.map_or(0, |c| c.media.audios),
            latency_ms,
            trace_id = %trace_ids.trace_id(),
            span_id = %trace_ids.span_id(),
            "http_request",
        );
    }
    // The root span rides the body too: for a streaming completion the handler
    // returning is the start of the wait, not the end.
    resp.map(|body| {
        crate::server::inflight::track_body(crate::server::spans::trace_body(body, span), inflight)
    })
}

/// Middleware: log 413 PAYLOAD_TOO_LARGE responses with the request method and
/// full URI, at WARN, so an operator investigating "client X gets 413s" has a
/// server-side breadcrumb. `access_log_and_record` already logs the 413 at INFO,
/// but only with the route template — this adds the query string and raises the
/// level, because a body-limit rejection is a client-configuration problem
/// rather than routine traffic.
async fn log_413(req: Request, next: Next) -> Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let resp = next.run(req).await;
    if resp.status() == StatusCode::PAYLOAD_TOO_LARGE {
        tracing::warn!(
            %method,
            %uri,
            "request rejected with 413 PAYLOAD_TOO_LARGE (body exceeded route limit)",
        );
    }
    resp
}

/// A Messages route: body limit, 413 logging and the Anthropic 413 envelope.
fn messages_route(
    route: MethodRouter<Arc<AppContext>>,
    max_body_bytes: usize,
) -> MethodRouter<Arc<AppContext>> {
    route
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(middleware::from_fn(log_413))
        .layer(middleware::from_fn(
            crate::server::routes::messages::envelope_413,
        ))
}

pub fn build_router(ctx: Arc<AppContext>) -> Router {
    build_router_with_body_limit(ctx, max_chat_body_bytes())
}

/// [`build_router`] with an explicit request-body cap on the inference routes,
/// in place of the one resolved from the environment.
pub fn build_router_with_body_limit(ctx: Arc<AppContext>, max_body_bytes: usize) -> Router {
    let router = Router::new()
        .route("/healthz", get(crate::server::routes::health::healthz))
        .route("/readyz", get(crate::server::routes::health::readyz))
        // Aliases of the probes above: the engine's `/health`, and the
        // `/liveness` and `/readiness` paths deployments poll.
        .route("/health", get(crate::server::routes::health::healthz))
        .route("/liveness", get(crate::server::routes::health::healthz))
        .route("/readiness", get(crate::server::routes::health::readyz))
        .route("/metrics", get(crate::server::routes::metrics::metrics))
        .route(
            "/v1/models",
            get(crate::server::routes::models::list_models),
        )
        .route(
            "/workers",
            get(crate::server::routes::workers::list_workers)
                .post(crate::server::routes::workers::create_worker),
        )
        .route(
            "/workers/{*id}",
            get(crate::server::routes::workers::get_worker)
                .put(crate::server::routes::workers::replace_worker)
                .delete(crate::server::routes::workers::remove_worker),
        )
        .route(
            "/v1/tokenize",
            post(crate::server::routes::tokenize::tokenize),
        )
        .route(
            "/v1/detokenize",
            post(crate::server::routes::tokenize::detokenize),
        )
        .route(
            "/v1/chat/completions",
            post(crate::server::routes::chat::chat_completions)
                .layer(DefaultBodyLimit::max(max_body_bytes))
                .layer(middleware::from_fn(log_413)),
        )
        .route(
            "/v1/responses",
            post(crate::server::routes::responses::responses)
                .layer(DefaultBodyLimit::max(max_body_bytes))
                .layer(middleware::from_fn(log_413)),
        )
        .route(
            "/v1/messages",
            messages_route(
                post(crate::server::routes::messages::messages),
                max_body_bytes,
            ),
        )
        .route(
            "/v1/messages/count_tokens",
            messages_route(
                post(crate::server::routes::messages::count_tokens),
                max_body_bytes,
            ),
        )
        .route(
            "/v1/completions",
            post(crate::server::routes::chat::completions)
                .layer(DefaultBodyLimit::max(max_body_bytes))
                .layer(middleware::from_fn(log_413)),
        )
        .route(
            "/generate",
            post(crate::server::routes::chat::generate)
                .put(crate::server::routes::chat::generate)
                .layer(DefaultBodyLimit::max(max_body_bytes))
                .layer(middleware::from_fn(log_413)),
        )
        .route(
            "/v1/embeddings",
            post(crate::server::routes::chat::embeddings)
                .layer(DefaultBodyLimit::max(max_body_bytes))
                .layer(middleware::from_fn(log_413)),
        )
        .route(
            "/v1/classify",
            post(crate::server::routes::chat::classify)
                .layer(DefaultBodyLimit::max(max_body_bytes))
                .layer(middleware::from_fn(log_413)),
        )
        .route(
            "/v1/rerank",
            post(crate::server::routes::chat::rerank)
                .put(crate::server::routes::chat::rerank)
                .layer(DefaultBodyLimit::max(max_body_bytes))
                .layer(middleware::from_fn(log_413)),
        )
        .route(
            "/flush_cache",
            post(crate::server::routes::cache::flush_cache),
        )
        .route(
            crate::state::kv_events::bootstrap::SNAPSHOT_PATH,
            get(crate::server::routes::cache::kv_snapshot),
        )
        .route(
            "/server_info",
            get(crate::server::routes::worker_info::server_info),
        )
        .route(
            "/model_info",
            get(crate::server::routes::worker_info::model_info),
        )
        .route(
            "/health_generate",
            get(crate::server::routes::worker_info::health_generate),
        )
        // The `/get_` names are the engine's older aliases.
        .route(
            "/get_server_info",
            get(crate::server::routes::worker_info::server_info),
        )
        .route(
            "/get_model_info",
            get(crate::server::routes::worker_info::model_info),
        );
    let router = crate::server::routes::unsupported::UNSUPPORTED_PATHS
        .iter()
        .fold(router, |router, path| {
            router.route(path, any(crate::server::routes::unsupported::unsupported))
        });
    // A route that panics on purpose, so the panic-handling layers below are
    // exercised as `build_router` actually composes them. Without it the layers
    // could be deleted from this function and every test would still pass.
    #[cfg(test)]
    let router = router.route(
        "/__test_panic",
        get(|| async {
            panic!("handler exploded");
            #[allow(unreachable_code)]
            StatusCode::OK
        }),
    );
    router
        // Convert a handler panic into a 500 response. hyper otherwise catches
        // the panic and drops the connection WITHOUT a Response, so the failure
        // never reaches the `access_log_and_record` middleware below and is
        // invisible to both the edge counters and the access log. Positioned
        // INNER relative to that middleware (added before it, so it sits closer
        // to the handlers) so the synthesized 500 is observed and counted.
        //
        // The response is built from `ApiError::Internal` rather than
        // tower-http's default plain-text body, so a panic answers with the same
        // JSON envelope and `x-router-error-code` as every other
        // router-originated error instead of punching a hole in that contract.
        .layer(CatchPanicLayer::custom(
            |_: Box<dyn std::any::Any + Send>| {
                ApiError::Internal(anyhow::anyhow!("handler panicked")).into_response()
            },
        ))
        // After routing, so MatchedPath is set for every route.
        .layer(middleware::from_fn_with_state(
            ctx.clone(),
            access_log_and_record,
        ))
        .with_state(ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::metrics::{MediaCounts, RequestOutcome};
    use axum::body::Body;
    use axum::http::Request;
    use std::sync::Mutex;
    use tower::ServiceExt;
    use tracing_subscriber::fmt::MakeWriter;

    /// Capture the `tracing` output of one test into a buffer.
    #[derive(Clone)]
    struct VecWriter(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for VecWriter {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for VecWriter {
        type Writer = VecWriter;
        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    /// Install a permissive global subscriber once per test binary.
    ///
    /// `tracing` caches each callsite's "interest" the first time it is hit. Under
    /// the parallel test harness a thread with no subscriber of its own evaluates
    /// the `http_request` callsite against `NoSubscriber`, which caches it as
    /// *never* interested — after which a per-test `set_default` capture on another
    /// thread records nothing, and an access-log assertion fails depending only on
    /// which test ran first. A global subscriber that is interested in everything
    /// keeps the callsite live; it discards what it receives, so per-test
    /// `set_default` buffers stay isolated to their own thread.
    fn prime_tracing_callsites() {
        static PRIMED: OnceLock<()> = OnceLock::new();
        PRIMED.get_or_init(|| {
            let _ = tracing::subscriber::set_global_default(
                tracing_subscriber::fmt()
                    .with_max_level(tracing::Level::TRACE)
                    .with_writer(std::io::sink)
                    .finish(),
            );
        });
    }

    /// Install a buffer-backed subscriber for the current thread. The returned
    /// guard must stay alive for the duration of the capture.
    fn capture_logs() -> (Arc<Mutex<Vec<u8>>>, tracing::subscriber::DefaultGuard) {
        prime_tracing_callsites();
        let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(VecWriter(buf.clone()))
            .finish();
        let guard = tracing::subscriber::set_default(subscriber);
        (buf, guard)
    }

    fn captured(buf: &Arc<Mutex<Vec<u8>>>) -> String {
        String::from_utf8(buf.lock().unwrap().clone()).unwrap()
    }

    /// Metric labels must stay bounded: standard verbs pass through, but an
    /// arbitrary RFC-7230 extension token (which reaches this middleware before
    /// axum's 405) collapses to `other` so it can't explode label cardinality.
    #[test]
    fn normalize_method_collapses_unknown_verbs() {
        use axum::http::Method;
        assert_eq!(normalize_method(&Method::GET), "GET");
        assert_eq!(normalize_method(&Method::POST), "POST");
        let exotic = Method::from_bytes(b"BREW").unwrap();
        assert_eq!(
            normalize_method(&exotic),
            "other",
            "an unknown verb must collapse to `other`, not mint a new label series",
        );
    }

    /// An unrouted path must collapse to `route="unmatched"` and never put the
    /// raw URI in a metric label — otherwise any caller could mint unbounded
    /// label series by walking made-up paths.
    #[tokio::test]
    async fn unmatched_route_does_not_leak_the_raw_uri_into_metrics() {
        let ctx = Arc::new(AppContext::stub());
        let req = Request::builder()
            .method("GET")
            .uri("/not/a/real/route-9f3c")
            .body(Body::empty())
            .unwrap();
        let res = build_router(Arc::clone(&ctx)).oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);

        let m = ctx.metrics.render();
        assert!(
            m.contains(r#"sgl_router_requests_total{route="unmatched",method="GET"} 1"#),
            "an unrouted request must be counted under route=\"unmatched\": {m}",
        );
        assert!(
            !m.contains("route-9f3c"),
            "the raw URI must never reach a metric label: {m}",
        );
    }

    /// A handler panic must become a 500 that the `access_log_and_record`
    /// middleware still observes. hyper catches a handler panic and drops the
    /// connection WITHOUT producing a Response, so without the catch-panic layer
    /// the failure is invisible to the edge counters and the access log; and the
    /// middleware must be OUTER (applied after) so it counts the synthesized
    /// 500. Driven through the real `build_router` — via the `#[cfg(test)]`
    /// panic route it registers — so deleting either layer from production code
    /// fails this test rather than only the ordering being pinned.
    ///
    /// The 500 must also carry the ordinary router error envelope: a panic is a
    /// router-originated error, and commit-1's contract says every one of those
    /// is machine-readable through `x-router-error-code`.
    #[tokio::test]
    async fn handler_panic_becomes_a_counted_500_with_the_router_error_envelope() {
        let ctx = Arc::new(AppContext::stub());
        let req = Request::builder()
            .method("GET")
            .uri("/__test_panic")
            .body(Body::empty())
            .unwrap();
        let res = build_router(Arc::clone(&ctx)).oneshot(req).await.unwrap();
        assert_eq!(
            res.status(),
            StatusCode::INTERNAL_SERVER_ERROR,
            "a handler panic must surface as 500, not a dropped connection",
        );
        assert_eq!(
            res.headers()
                .get("x-router-error-code")
                .and_then(|v| v.to_str().ok()),
            Some("internal_error"),
            "a panic-500 must carry the same error envelope as every other \
             router-originated error",
        );
        let m = ctx.metrics.render();
        assert!(
            m.contains(
                r#"sgl_router_responses_total{route="/__test_panic",method="GET",status_code="500"} 1"#
            ),
            "the middleware must observe and count the panic-500; got:\n{m}",
        );
    }

    /// A request rejected BEFORE any handler runs — here an unrouted path, which
    /// axum 404s with no handler involved at all — must still produce an access
    /// log line. This is the gap a per-handler log cannot close: the response
    /// exists, but no handler ever saw the request. The same site covers the
    /// body-limit 413, the extractor 400 from a client that drops mid-upload,
    /// and the `?` short-circuits inside a handler.
    #[tokio::test]
    async fn request_that_never_reaches_a_handler_is_still_logged() {
        let (buf, _guard) = capture_logs();
        let ctx = Arc::new(AppContext::stub());
        let req = Request::builder()
            .method("GET")
            .uri("/nope")
            .header("x-request-id", "rid-unrouted")
            .body(Body::empty())
            .unwrap();
        let res = build_router(ctx).oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);

        let logs = captured(&buf);
        assert!(
            logs.contains("http_request") && logs.contains("rid-unrouted"),
            "every request must be logged by the middleware; captured:\n{logs}",
        );
        assert!(
            logs.contains("status=404") && logs.contains("outcome=\"client_error\""),
            "the access log must carry the final status and its outcome; captured:\n{logs}",
        );
    }

    /// A routed request carries the worker and model it was dispatched to, via
    /// the [`RequestLogContext`] its handler attaches to the response — so the
    /// one central log line can still answer "which engine served this?". The
    /// middleware cannot see that itself; without the extension the fields would
    /// be blank on every line.
    #[tokio::test]
    async fn routed_response_context_names_the_worker_in_the_access_log() {
        let (buf, _guard) = capture_logs();
        let ctx = Arc::new(AppContext::stub());
        let app = Router::new()
            .route(
                "/routed",
                get(|| async {
                    let mut resp = StatusCode::OK.into_response();
                    resp.extensions_mut().insert(RequestLogContext {
                        worker_url: "http://worker-a:30000".into(),
                        model_id: "tiny".into(),
                        streaming: false,
                        outcome: RequestOutcome::Cancelled,
                        engine_rid: Some("1f0c2b7a4e9d4f3ab6c5d8e7f0a1b2c3".into()),
                        media: MediaCounts {
                            images: 2,
                            videos: 0,
                            audios: 1,
                        },
                    });
                    resp
                }),
            )
            .layer(middleware::from_fn_with_state(
                Arc::clone(&ctx),
                access_log_and_record,
            ));

        let req = Request::builder()
            .method("GET")
            .uri("/routed")
            .body(Body::empty())
            .unwrap();
        let res = app.oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let logs = captured(&buf);
        assert!(
            logs.contains("worker=\"http://worker-a:30000\"") && logs.contains("model=\"tiny\""),
            "a routed request must be logged with its worker and model; captured:\n{logs}",
        );
        assert!(
            logs.contains("engine_rid=\"1f0c2b7a4e9d4f3ab6c5d8e7f0a1b2c3\"")
                && logs.contains("request_id="),
            "the minted rid must be logged beside the caller's request id; captured:\n{logs}",
        );
        assert!(
            logs.contains("images=2") && logs.contains("videos=0") && logs.contains("audios=1"),
            "a routed request must be logged with its media counts; captured:\n{logs}",
        );
        // The handler's outcome must win over the status-derived fallback —
        // otherwise the log and `worker_requests_total` can disagree about a
        // request the handler classified itself (here, a cancellation served
        // with a 200 head, which no status could reveal).
        assert!(
            logs.contains("outcome=\"cancelled\"") && !logs.contains("outcome=\"success\""),
            "the handler's own outcome must win over the status fallback; captured:\n{logs}",
        );
    }

    /// A SUCCEEDING infra probe (`/healthz`, `/readyz`, `/metrics`) is polled
    /// every few seconds by the kubelet and Prometheus, so it logs at DEBUG and
    /// a default INFO subscriber sees nothing — otherwise probe traffic buries
    /// real API traffic. It is still counted in both edge counters.
    ///
    /// The non-infra request in the same test is a positive control: without it
    /// the negative assertion would also pass if log capture silently broke and
    /// the buffer were simply empty.
    #[tokio::test]
    async fn successful_infra_probe_is_counted_but_not_logged_at_info() {
        let (buf, _guard) = capture_logs();
        let ctx = Arc::new(AppContext::stub());
        let req = Request::builder()
            .method("GET")
            .uri("/healthz")
            .body(Body::empty())
            .unwrap();
        let res = build_router(Arc::clone(&ctx)).oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        assert!(
            !captured(&buf).contains("/healthz"),
            "a healthy probe must not reach the INFO access log; captured:\n{}",
            captured(&buf),
        );

        // Positive control: a non-infra request through the same capture must
        // produce a line, proving the absence above is the filter and not a
        // broken subscriber.
        let control = Request::builder()
            .method("GET")
            .uri("/nope")
            .body(Body::empty())
            .unwrap();
        let _ = build_router(Arc::clone(&ctx))
            .oneshot(control)
            .await
            .unwrap();
        assert!(
            captured(&buf).contains("http_request"),
            "log capture is broken — the negative assertion above proves nothing; captured:\n{}",
            captured(&buf),
        );

        let m = ctx.metrics.render();
        assert!(
            m.contains(r#"sgl_router_requests_total{route="/healthz",method="GET"} 1"#)
                && m.contains(
                    r#"sgl_router_responses_total{route="/healthz",method="GET",status_code="200"} 1"#
                ),
            "infra probes must still be counted at the edge: {m}",
        );
    }

    /// A FAILING infra probe is the opposite of noise: a pod dropping out of
    /// readiness is an incident signal, and demoting it to DEBUG alongside the
    /// healthy polls would hide the transition an operator most needs to see.
    #[tokio::test]
    async fn failing_readiness_probe_is_logged_at_info() {
        let (buf, _guard) = capture_logs();
        // A stub context has never been marked ready, so /readyz answers 503.
        let ctx = Arc::new(AppContext::stub());
        assert!(!ctx.is_ready(), "stub context must start unready");

        let req = Request::builder()
            .method("GET")
            .uri("/readyz")
            .body(Body::empty())
            .unwrap();
        let res = build_router(Arc::clone(&ctx)).oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);

        let logs = captured(&buf);
        assert!(
            logs.contains("http_request")
                && logs.contains("/readyz")
                && logs.contains("status=503"),
            "a failing readiness probe must reach the INFO access log; captured:\n{logs}",
        );
    }

    /// The probe aliases answer exactly as the probes they alias: a stub
    /// context is alive but never marked ready.
    #[tokio::test]
    async fn probe_aliases_answer_like_healthz_and_readyz() {
        let ctx = Arc::new(AppContext::stub());
        for (uri, want) in [
            ("/health", StatusCode::OK),
            ("/liveness", StatusCode::OK),
            ("/readiness", StatusCode::SERVICE_UNAVAILABLE),
        ] {
            let req = Request::builder()
                .method("GET")
                .uri(uri)
                .body(Body::empty())
                .unwrap();
            let res = build_router(Arc::clone(&ctx)).oneshot(req).await.unwrap();
            assert_eq!(res.status(), want, "{uri}");
        }
    }

    /// The `method` label must be bounded where it is USED, not merely where it
    /// is computed: `normalize_method` existing is worthless if a call site
    /// still passes the raw verb. An RFC-7230 extension token reaches this
    /// middleware before axum's method-router can answer 405, so drive a made-up
    /// verb through the real router and read the metric back.
    #[tokio::test]
    async fn unknown_verb_is_collapsed_in_the_metric_labels() {
        let ctx = Arc::new(AppContext::stub());
        let req = Request::builder()
            .method(axum::http::Method::from_bytes(b"BREW").unwrap())
            .uri("/healthz")
            .body(Body::empty())
            .unwrap();
        let _ = build_router(Arc::clone(&ctx)).oneshot(req).await.unwrap();

        let m = ctx.metrics.render();
        assert!(
            m.contains(r#"method="other""#),
            "an unknown verb must be counted under method=\"other\": {m}",
        );
        assert!(
            !m.contains("BREW"),
            "the raw verb must never reach a metric label: {m}",
        );
    }

    /// `build_router` takes its body cap from `SGLANG_ROUTER_MAX_BODY_BYTES`.
    /// The cap is resolved once per process, so the check runs in a child copy
    /// of this test binary with the variable set.
    #[test]
    fn build_router_takes_the_body_cap_from_the_env() {
        use crate::server::routes::chat::{max_chat_body_bytes, SGLANG_ROUTER_MAX_BODY_BYTES};
        const CHILD: &str = "SGL_ROUTER_TEST_BODY_CAP_CHILD";
        const CAP: usize = 4096;
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "server::app::tests::build_router_takes_the_body_cap_from_the_env",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env(SGLANG_ROUTER_MAX_BODY_BYTES, CAP.to_string())
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        assert_eq!(max_chat_body_bytes(), CAP);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let status = |len: usize| {
            let req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(vec![b' '; len]))
                .unwrap();
            runtime.block_on(async {
                build_router(Arc::new(AppContext::stub()))
                    .oneshot(req)
                    .await
                    .unwrap()
                    .status()
            })
        };
        assert_eq!(status(CAP + 1), StatusCode::PAYLOAD_TOO_LARGE);
        // At the cap the body reaches the handler, which rejects the blank JSON.
        assert_ne!(status(CAP), StatusCode::PAYLOAD_TOO_LARGE);
    }
}
