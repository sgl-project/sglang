// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults as build_policy_registry;
use sgl_router::proxy::{ClosedConnection, Proxy};
use sgl_router::server::app::{build_router, build_router_with_body_limit};
use sgl_router::server::app_context::AppContext;
use sgl_router::server::routes::chat::max_chat_body_bytes;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{WireProtocol, Worker, WorkerRegistry};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use sgl_router::state::load_monitor::router_inflight_load::{
    spawn_janitor, JanitorHandle, RouterInflightLoadRegistry,
};
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

mod cancellation;
mod reorg;

const TEST_TIMEOUT: Duration = Duration::from_secs(5);

fn config_for(_worker_url: &str) -> Config {
    Config {
        server: ServerConfig {
            host: "0".into(),
            port: 0,
            ..Default::default()
        },
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: "tiny".into(),
            tokenizer_path: Some("tests/fixtures/plain-text-chat/tokenizer.json".into()),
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
            circuit_breaker: None,
            cache_aware: None,
            sticky: None,
            affinity: None,
            fused: None,
            eligibility: None,
            sampling_overrides: Default::default(),
            default_chat_template_kwargs: Default::default(),
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec!["http://placeholder:0".into()],
        }),
        proxy: ProxyConfig::default(),
        router_inflight_load: InflightLoadConfig::default(),
    }
}

fn build_ctx_with_worker(url: &str) -> Arc<AppContext> {
    build_ctx_with_worker_and_proxy(url, Proxy::new(TEST_TIMEOUT).unwrap())
}

fn build_ctx_with_worker_and_proxy(url: &str, proxy: Proxy) -> Arc<AppContext> {
    let cfg = config_for(url);
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let spec = WorkerSpec {
        id: WorkerId("w1".into()),
        url: url.to_string(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    };
    let _ = registry.add_with_cb(spec, Some(Default::default()), WireProtocol::default());
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    // Per-request worker URLs flow from the registry through
    // `forward_*_to(&worker.url, ...)`; the proxy itself is URL-less.
    Arc::new(AppContext::new(
        cfg,
        tokenizers,
        Arc::new(proxy),
        registry,
        policies,
    ))
}

/// Expire requests after 50ms; keep the janitor handle alive during the test.
fn build_ctx_with_janitor(url: &str) -> (Arc<AppContext>, JanitorHandle) {
    let cfg = config_for(url);
    let registry = Arc::new(WorkerRegistry::default());
    let _ = registry.add(WorkerSpec {
        id: WorkerId("w1".into()),
        url: url.to_string(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    });
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(TEST_TIMEOUT).unwrap());
    let router_inflight_load = RouterInflightLoadRegistry::new(
        Arc::new(sgl_router::state::load_monitor::router_inflight_load::SystemTimeClock),
        Duration::from_millis(50),
    );
    let janitor = spawn_janitor(Arc::clone(&router_inflight_load), Duration::from_millis(20));
    let ctx = Arc::new(AppContext::with_router_inflight_load(
        cfg,
        tokenizers,
        proxy,
        registry,
        policies,
        router_inflight_load,
    ));
    (ctx, janitor)
}

#[tokio::test]
async fn non_streaming_returns_200() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "ok");
}

/// Edge counters fire through the real middleware: `requests_total` at entry +
/// `responses_total` on exit, with matched-route/method labels. The unit tests
/// call record_* directly, so this is the only check that the middleware is
/// actually wired (MatchedPath -> record_ingress / record_response).
#[tokio::test]
async fn edge_counters_recorded_through_middleware() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let _ = res.into_body().collect().await;

    let m = ctx.metrics.render();
    // intake — counted at entry by the middleware (the path unit tests miss)
    assert!(
        m.contains(r#"sgl_router_requests_total{route="/v1/chat/completions",method="POST"} 1"#),
        "edge intake counter missing; got:\n{m}",
    );
    // response — counted on the way out by the middleware
    assert!(
        m.contains(
            r#"sgl_router_responses_total{route="/v1/chat/completions",method="POST",status_code="200"} 1"#
        ),
        "edge response counter missing; got:\n{m}",
    );
}

#[tokio::test]
async fn non_streaming_upstream_unreachable_returns_502_unreachable() {
    // Bind a port, drop it — guarantees a closed/refused TCP destination.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);

    let ctx = build_ctx_with_worker(&dead_url);
    let app = build_router(ctx);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "upstream_unreachable"
    );
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let body_str = String::from_utf8_lossy(&bytes);
    assert!(
        body_str.contains("\"code\":\"upstream_unreachable\""),
        "body: {body_str}"
    );
    // Generic message — must not leak reqwest source or worker URL.
    assert!(
        !body_str.contains(&dead_url),
        "worker URL must not leak in client-visible body: {body_str}"
    );
}

#[tokio::test]
async fn streaming_chunks_pass_through() {
    let chunks: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let worker = crate::common::mock_worker::MockWorker::start(chunks.clone()).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        res.headers().get("content-type").unwrap().to_str().unwrap(),
        "text/event-stream; charset=utf-8"
    );

    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let data = crate::common::streaming::parse_sse_data(&bytes);
    assert_eq!(data.len(), 3);
    assert!(data[0].contains("\"Hel\""));
    assert!(data[1].contains("\"lo\""));
    assert_eq!(data[2], "[DONE]");
}

#[tokio::test]
async fn streaming_first_chunk_before_completion() {
    let chunks: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let worker = crate::common::mock_worker::MockWorker::start(chunks).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();

    // Asserting first-byte timing under axum::Body::from_stream requires
    // poll-by-poll instrumentation; here we only sanity-check that the body
    // collects at all so that a regression that buffers the entire stream
    // before yielding will at minimum still pass through bytes.
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    assert!(bytes.windows(5).any(|w| w == b"first"));
}

/// A successful (2xx) streaming request records both TTFT (fired by the SSE
/// pump on the first chunk) and end-to-end request_duration (recorded by the
/// drop-guard when the stream completes). End-to-end coverage of the chat
/// handler installing the hooks — the sse-level unit tests only cover the
/// pump primitive in isolation.
#[tokio::test]
async fn streaming_2xx_request_records_ttft_and_duration() {
    let chunks: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let worker = crate::common::mock_worker::MockWorker::start(chunks).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    // Draining drives the pump to completion: fires the TTFT hook on the
    // first chunk and drops the duration guard at stream end.
    let _ = res.into_body().collect().await.unwrap().to_bytes();
    // The duration guard records from the pump task; give it a beat to drop,
    // matching the active-load streaming tests' synchronization.
    tokio::time::sleep(Duration::from_millis(20)).await;

    let m = ctx.metrics.render();
    assert!(
        m.contains(r#"sgl_router_ttft_seconds_count{model_id="tiny"} 1"#),
        "TTFT must be recorded once for a 2xx streaming request; got:\n{m}",
    );
    assert!(
        m.contains(r#"sgl_router_request_duration_seconds_count{model_id="tiny"} 1"#),
        "request_duration must be recorded at stream completion; got:\n{m}",
    );
}

/// A non-2xx streaming response must NOT record TTFT (the error body is not a
/// generated token — the gate lives in `Proxy::forward_streaming_to`), but it
/// MUST still record request_duration (latency of a failed request matters)
/// and the response status. Guards the 2xx-gating decision end-to-end.
#[tokio::test]
async fn streaming_5xx_request_records_duration_and_status_but_not_ttft() {
    let worker = crate::common::mock_worker::MockWorker::start_returning_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        serde_json::json!({"error": "boom"}),
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let _ = res.into_body().collect().await;
    tokio::time::sleep(Duration::from_millis(20)).await;

    let m = ctx.metrics.render();
    assert!(
        !m.contains("sgl_router_ttft_seconds_count{"),
        "TTFT must NOT be recorded for a non-2xx streaming response; got:\n{m}",
    );
    assert!(
        m.contains(
            r#"sgl_router_responses_total{route="/v1/chat/completions",method="POST",status_code="500"} 1"#
        ),
        "the 500 status must be counted; got:\n{m}",
    );
    assert!(
        m.contains(r#"sgl_router_request_duration_seconds_count{model_id="tiny"} 1"#),
        "request_duration must be recorded even for a failed streaming request; got:\n{m}",
    );
}

#[tokio::test]
async fn concurrent_streams_are_isolated() {
    let chunks_a: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"AAA\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let chunks_b: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"BBB\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let worker_a = crate::common::mock_worker::MockWorker::start(chunks_a).await;
    let worker_b = crate::common::mock_worker::MockWorker::start(chunks_b).await;

    let ctx_a = build_ctx_with_worker(&worker_a.url);
    let ctx_b = build_ctx_with_worker(&worker_b.url);
    let app_a = build_router(ctx_a);
    let app_b = build_router(ctx_b);

    let req = |stream| {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "model": "tiny",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": stream
                }))
                .unwrap(),
            ))
            .unwrap()
    };

    let (ra, rb) = tokio::join!(app_a.oneshot(req(true)), app_b.oneshot(req(true)),);
    let body_a = ra.unwrap().into_body().collect().await.unwrap().to_bytes();
    let body_b = rb.unwrap().into_body().collect().await.unwrap().to_bytes();
    assert!(body_a.windows(3).any(|w| w == b"AAA"));
    assert!(body_b.windows(3).any(|w| w == b"BBB"));
    assert!(!body_a.windows(3).any(|w| w == b"BBB"));
    assert!(!body_b.windows(3).any(|w| w == b"AAA"));
}

#[tokio::test]
async fn streaming_upstream_5xx_preserves_content_type() {
    let worker = crate::common::mock_worker::MockWorker::start_returning_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        serde_json::json!({"error": {"type": "upstream", "message": "boom"}}),
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        res.headers().get("content-type").unwrap().to_str().unwrap(),
        "application/json",
        "router must preserve upstream content-type on error, not force text/event-stream"
    );
}

#[tokio::test]
async fn non_streaming_upstream_429_preserved() {
    // Regression: a legitimate worker 4xx (rate limit, invalid model, etc.)
    // must be proxied verbatim. The router is only a 502-wrapper for
    // transport failures (connect/dns/timeout); upstream-application errors
    // are OpenAI-compatible passthrough.
    let upstream_body = serde_json::json!({
        "error": {
            "type": "rate_limit_error",
            "message": "Too many requests",
            "code": "rate_limit_exceeded"
        }
    });
    let worker = crate::common::mock_worker::MockWorker::start_returning_error(
        StatusCode::TOO_MANY_REQUESTS,
        upstream_body.clone(),
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(
        res.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "non-streaming upstream 4xx must be proxied verbatim",
    );
    assert_eq!(
        res.headers().get("content-type").unwrap().to_str().unwrap(),
        "application/json",
    );
    // Router envelope headers must NOT be set — this is upstream's response.
    // Their absence is exactly how a gateway tells "the engine said this" from
    // "the router said this".
    assert!(
        res.headers().get("x-router-error-code").is_none(),
        "router envelope header must NOT be set on upstream-passthrough responses",
    );
    assert!(
        res.headers().get("x-router-upstream-status").is_none(),
        "no status was synthesized over the worker, so no x-router-upstream-status",
    );
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let got: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(got, upstream_body, "body bytes must round-trip unchanged");
}

#[tokio::test]
async fn non_streaming_upstream_500_preserved() {
    // Regression: worker-side 5xx (model crashed, OOM, etc.) is proxied
    // verbatim on non-streaming requests. Mirrors streaming behaviour. Only
    // transport failures get 502-wrapped.
    let upstream_body = serde_json::json!({
        "error": {"type": "server_error", "message": "internal worker failure"}
    });
    let worker = crate::common::mock_worker::MockWorker::start_returning_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        upstream_body.clone(),
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        res.headers().get("x-router-error-code").is_none(),
        "router envelope must NOT wrap upstream 5xx — passthrough",
    );
    assert!(
        res.headers().get("x-router-upstream-status").is_none(),
        "a complete worker 500 is forwarded verbatim — distinct from a \
         synthesized 502 mid-body drop, which DOES echo the worker status",
    );
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let got: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(got, upstream_body);
}

/// A response the router FORWARDS from a worker with a non-2xx status is an
/// `Ok(Response)` at the router layer — only transport failures become `Err`.
/// The per-worker `worker_requests_total` outcome must therefore be derived from
/// the client-visible HTTP status, not from `Result::Ok`/`Err`: a forwarded 5xx
/// is counted `outcome="error"`, NOT credited as a success.
#[tokio::test]
async fn forwarded_5xx_records_worker_outcome_error_not_success() {
    let worker = crate::common::mock_worker::MockWorker::start_returning_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        serde_json::json!({"error": {"type": "server_error", "message": "boom"}}),
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let _ = res.into_body().collect().await.unwrap().to_bytes();

    let m = ctx.metrics.render();
    let error_line = format!(
        r#"sgl_router_worker_requests_total{{worker_url="{}",model_id="tiny",mode="plain",outcome="error"}} 1"#,
        worker.url,
    );
    assert!(
        m.contains(&error_line),
        "a forwarded 5xx must be counted as outcome=\"error\"; got:\n{m}",
    );
    let success_line = format!(
        r#"sgl_router_worker_requests_total{{worker_url="{}",model_id="tiny",mode="plain",outcome="success"}}"#,
        worker.url,
    );
    assert!(
        !m.contains(&success_line),
        "a forwarded 5xx must NOT be credited as a success; got:\n{m}",
    );
}

/// Buffer-backed `tracing` writer so a test can assert on the access log.
#[derive(Clone)]
struct VecWriter(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for VecWriter {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for VecWriter {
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
    static PRIMED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    PRIMED.get_or_init(|| {
        let _ = tracing::subscriber::set_global_default(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::TRACE)
                .with_writer(std::io::sink)
                .finish(),
        );
    });
}

/// The access-log line for a DISPATCHED request must name the worker it was
/// dispatched to. Only the chat handler knows that, so it attaches a
/// `RequestLogContext` to the response — including on the post-dispatch error
/// path, which is where "which engine failed" matters most. Without the attach
/// the line is still emitted, just anonymous, so only a log assertion catches a
/// regression here.
#[tokio::test]
async fn dispatched_error_names_its_worker_in_the_access_log() {
    prime_tracing_callsites();
    let buf = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(VecWriter(buf.clone()))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    // A worker that accepts the connection then drops it mid-body: dispatch
    // succeeds, the request fails afterwards.
    let worker = crate::common::mock_worker::MockWorker::start_returning_partial_body(
        StatusCode::OK,
        b"{\"partial\": ",
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-request-id", "rid-dispatched-error")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = build_router(ctx.clone()).oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_GATEWAY);
    let _ = res.into_body().collect().await.unwrap().to_bytes();

    let logs = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    let line = logs
        .lines()
        .find(|l| l.contains("rid-dispatched-error"))
        .unwrap_or_else(|| panic!("no access-log line for the request; captured:\n{logs}"));
    assert!(
        line.contains(&format!(r#"worker="{}""#, worker.url)),
        "a dispatched failure must name its worker: {line}",
    );
    assert!(
        line.contains(r#"model="tiny""#) && line.contains(r#"outcome="error""#),
        "a dispatched failure must carry model and outcome=error: {line}",
    );
}

#[tokio::test]
async fn non_streaming_upstream_4xx_body_passthrough() {
    // Regression: the worker's response bytes must reach the client
    // unmodified — no router envelope wrap, no field rewriting.
    //
    // We register `tiny` as the model so the handler resolves it against
    // the registry, then have the worker simulate a 4xx — this test is
    // about *upstream-returned* errors passing through, not about a
    // router-side model-not-found error.
    let upstream_body = serde_json::json!({
        "error": {"type": "invalid_request_error", "message": "bad input"}
    });
    let worker = crate::common::mock_worker::MockWorker::start_returning_error(
        StatusCode::BAD_REQUEST,
        upstream_body.clone(),
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    // Byte-exact passthrough — compare via Value to be insensitive to
    // whitespace, which is the only legal axis of variation for JSON.
    let got: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(got, upstream_body);
}

#[tokio::test]
async fn oversized_request_body_returns_413() {
    // Regression: the router must enforce a body-size cap on
    // `/v1/chat/completions`. A multi-MiB body from a hostile client must be
    // rejected at the layer BEFORE the handler reads it into memory, and
    // must NOT be forwarded to the upstream worker.
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    // One byte over the configured cap, so the test tracks the cap
    // (`max_chat_body_bytes()`) instead of a hardcoded size.
    let big = vec![b'x'; max_chat_body_bytes() + 1];
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(big))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(
        res.status(),
        StatusCode::PAYLOAD_TOO_LARGE,
        "oversized body must be rejected with 413; got: {}",
        res.status(),
    );
    // The worker must NOT have received the oversized payload.
    let captured = worker.captured.lock().unwrap();
    assert!(
        captured.last_body.is_none(),
        "router must not forward oversized body to upstream; got body of {} bytes",
        captured.last_body.as_ref().map(|b| b.len()).unwrap_or(0),
    );
}

#[tokio::test]
async fn configured_body_cap_applies_to_every_inference_route() {
    // A cap set at startup (SGLANG_ROUTER_MAX_BODY_BYTES) replaces the default
    // on every inference route: one byte over it is 413 and never reaches the
    // worker, and a chat exactly at it is forwarded.
    const CAP: usize = 4096;
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let app = build_router_with_body_limit(build_ctx_with_worker(&worker.url), CAP);

    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/generate",
        "/v1/embeddings",
        "/v1/classify",
        "/v1/rerank",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ] {
        let req = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(vec![b' '; CAP + 1]))
            .unwrap();
        let res = app.clone().oneshot(req).await.unwrap();
        assert_eq!(res.status(), StatusCode::PAYLOAD_TOO_LARGE, "{path}");
    }
    assert!(worker.captured.lock().unwrap().last_body.is_none());

    let empty = serde_json::json!({
        "model": "tiny",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": ""}],
    });
    let pad = CAP - serde_json::to_vec(&empty).unwrap().len();
    let mut at_cap = empty;
    at_cap["messages"][0]["content"] = "x".repeat(pad).into();
    let body = serde_json::to_vec(&at_cap).unwrap();
    assert_eq!(body.len(), CAP);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        worker.captured_json().await["messages"][0]["content"]
            .as_str()
            .map(str::len),
        Some(pad)
    );
}

#[tokio::test]
async fn chat_rejects_null_body_400() {
    // Regression: a JSON `null` body is syntactically valid JSON but is NOT
    // a chat-completions request shape. The router must reject it with 400
    // BadRequest and NOT forward it to the worker.
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from("null"))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "bad_request"
    );
    let captured = worker.captured.lock().unwrap();
    assert!(
        captured.last_body.is_none(),
        "router must NOT forward `null` body to worker; got: {:?}",
        captured.last_body,
    );
}

#[tokio::test]
async fn chat_rejects_array_body_400() {
    // Regression: a JSON array `[]` body is not a chat-completions request
    // shape (object expected). Router must 400 and not forward.
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from("[]"))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "bad_request"
    );
    let captured = worker.captured.lock().unwrap();
    assert!(captured.last_body.is_none());
}

#[tokio::test]
async fn chat_rejects_string_body_400() {
    // Regression: a JSON string `"hi"` is not a chat-completions request
    // shape. Router must 400 and not forward.
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from("\"hi\""))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "bad_request"
    );
    let captured = worker.captured.lock().unwrap();
    assert!(captured.last_body.is_none());
}

#[tokio::test]
async fn non_streaming_mid_body_drop_classified_as_upstream_body_incomplete() {
    // Regression: when the upstream replies with a status line and headers
    // but drops the connection mid-body, the failure is NOT
    // "upstream_unreachable" (the upstream demonstrably DID reply). It must
    // be classified as `upstream_body_incomplete` so the operator-visible
    // envelope reflects that the worker partially served the request — and the
    // worker's own status must survive in `x-router-upstream-status` rather
    // than being replaced by the router's synthesized 502.
    let worker = crate::common::mock_worker::MockWorker::start_returning_partial_body(
        StatusCode::OK,
        b"{\"partial\": ",
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(
        res.status(),
        StatusCode::BAD_GATEWAY,
        "mid-body drop must surface as 502",
    );
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "upstream_body_incomplete",
        "mid-body drop must be upstream_body_incomplete (worker DID reply), not upstream_unreachable",
    );
    assert_eq!(
        res.headers().get("x-router-upstream-status").unwrap(),
        "200",
        "the worker's own status must be echoed, not discarded behind the 502",
    );
}

#[tokio::test]
async fn malformed_json_returns_400_bad_request() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from("{not json}"))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "bad_request"
    );
    // Worker must NOT have received a body for this request.
    let captured = worker.captured.lock().unwrap();
    assert!(
        captured.last_body.is_none(),
        "router must not forward malformed JSON to upstream worker; got body: {:?}",
        captured.last_body
    );
}

#[tokio::test]
async fn no_healthy_workers_returns_503() {
    // Build a context with an empty registry for model "tiny" — no workers.
    let cfg = config_for("http://unused");
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default()); // empty — no workers added
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(TEST_TIMEOUT).unwrap());
    let ctx = Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies));
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "no_healthy_workers"
    );
}

/// A `--model-alias` is served as `--model-id`; any other name is served too
/// and forwarded as sent. The case: a gateway forwarding the engine's snapshot path.
#[tokio::test]
async fn model_alias_routes_as_the_configured_model() {
    const ALIAS: &str = "/weights-repo/snapshots/d89b007b";
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let mut cfg = config_for(&worker.url);
    cfg.model.aliases = vec![
        ALIAS.to_string(),
        "s3://bucket/model".into(),
        "s3://bucket/model:version".into(),
    ];
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    let spec = WorkerSpec {
        id: WorkerId("w1".into()),
        url: worker.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    };
    let _ = registry.add_with_cb(spec, Some(Default::default()), WireProtocol::default());
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(TEST_TIMEOUT).unwrap());
    let ctx = Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies));
    for (model, forwarded_model) in [
        (ALIAS, "tiny"),
        // SGLang's `base:adapter` LoRA syntax on an alias.
        ("/weights-repo/snapshots/d89b007b:my-lora", "tiny:my-lora"),
        ("s3://bucket/model", "tiny"),
        ("s3://bucket/model:my-lora", "tiny:my-lora"),
        ("s3://bucket/model:version", "tiny"),
        ("s3://bucket/model:version:my-lora", "tiny:my-lora"),
        ("tiny", "tiny"),
        ("tiny:my-lora", "tiny:my-lora"),
        ("dummy", "dummy"),
        (
            "/weights-repo/snapshots/other",
            "/weights-repo/snapshots/other",
        ),
        ("s3://bucket/other:my-lora", "s3://bucket/other:my-lora"),
    ] {
        for (path, mut body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/completions", serde_json::json!({"prompt": "hi"})),
            ("/v1/embeddings", serde_json::json!({"input": "hi"})),
            ("/v1/classify", serde_json::json!({"input": "hi"})),
        ] {
            body["model"] = model.into();
            let req = Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap();
            let res = build_router(Arc::clone(&ctx)).oneshot(req).await.unwrap();
            assert_eq!(res.status(), StatusCode::OK, "{path}: model {model}");
            let sent = worker.captured_json().await;
            assert_eq!(sent["model"], forwarded_model, "{path}: model {model}");
            assert_eq!(sent["lora_path"], serde_json::Value::Null);
        }
    }
}

/// A worker is registered for a model that is NOT the configured `cfg.model`.
/// A request naming that model is served as `cfg.model`, which has no
/// workers, so it is a 503 rather than traffic to the other model's worker.
#[tokio::test]
async fn worker_of_another_model_gets_no_traffic() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let cfg = config_for(&worker.url);
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    // Register a worker that claims to serve "ghost-7b" — a model the
    // policy registry knows nothing about.
    let _ = registry.add(WorkerSpec {
        id: WorkerId("w-ghost".into()),
        url: worker.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("ghost-7b".into())],
        ..Default::default()
    });
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(TEST_TIMEOUT).unwrap());
    let ctx = Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies));
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "ghost-7b",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        res.headers().get("x-router-error-code").unwrap(),
        "no_healthy_workers",
    );
    assert!(worker.captured.lock().unwrap().last_body.is_none());
}

#[tokio::test]
async fn forward_json_to_records_failure_on_body_drop() {
    // Regression: previously `forward_json_to` recorded breaker
    // success/failure right after headers — so a worker that returned
    // 200 OK and then dropped the body got credited as healthy. A worker
    // that does this repeatedly stays eligible. The fix moves the
    // breaker record to after the body completes, treating a body-drop
    // as failure.
    use sgl_router::health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
    use sgl_router::server::error::ApiError;
    use std::sync::Arc;
    use std::time::Duration;

    let worker = crate::common::mock_worker::MockWorker::start_returning_partial_body(
        StatusCode::OK,
        b"{\"par",
    )
    .await;

    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
        threshold: std::num::NonZeroU32::new(1).unwrap(),
        cool_down: Duration::from_secs(30),
    }));

    let headers = axum::http::HeaderMap::new();
    let body = bytes::Bytes::from(b"{}".to_vec());
    let res: Result<_, ApiError> = proxy
        .forward_json_to(
            &worker.url,
            WireProtocol::Http1,
            ClosedConnection::Resend,
            &breaker,
            "/v1/chat/completions",
            &headers,
            body,
            None,
        )
        .await;
    assert!(res.is_err(), "body drop should surface as ApiError");
    assert!(
        !breaker.would_allow(),
        "body drop must trip the breaker (threshold=1)"
    );
}

#[tokio::test]
async fn forward_json_to_records_success_only_after_body_completes() {
    // Counterpart of the body-drop regression: clean 2xx + clean body
    // MUST call `record_success` on the breaker, even if there were
    // prior failures. Without this, the breaker can never recover from
    // a transient failure spike — it would open on the threshold-th
    // failure and stay open until cool_down, ignoring any successful
    // traffic in between.
    //
    // An earlier version of this test only asserted `breaker.would_allow()`
    // after a single clean call against a fresh breaker, which is true
    // by default — the test never actually observed the success path
    // affecting breaker state. We instead seed one prior failure (one
    // short of threshold), make a clean call, then induce one more
    // failure. If `record_success` fired on the clean call, the failure
    // count is back to 1 and the breaker stays closed. If it didn't,
    // the count is now 2 and the breaker opens.
    use sgl_router::health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
    use sgl_router::server::error::ApiError;
    use std::sync::Arc;
    use std::time::Duration;

    let ok_worker = crate::common::mock_worker::MockWorker::start_returning_error(
        StatusCode::OK,
        serde_json::json!({}),
    )
    .await;
    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
        threshold: std::num::NonZeroU32::new(2).unwrap(),
        cool_down: Duration::from_secs(30),
    }));
    // Seed one prior failure (threshold-1) — breaker still admits.
    breaker.record_failure();
    assert!(
        breaker.would_allow(),
        "one failure under threshold=2 keeps the breaker closed (sanity)",
    );

    let headers = axum::http::HeaderMap::new();
    let res: Result<_, ApiError> = proxy
        .forward_json_to(
            &ok_worker.url,
            WireProtocol::Http1,
            ClosedConnection::Resend,
            &breaker,
            "/v1/chat/completions",
            &headers,
            bytes::Bytes::from_static(b"{}"),
            None,
        )
        .await;
    assert!(res.is_ok(), "clean OK call must succeed: {res:?}");

    // The observable side-effect of `record_success` on the OK body
    // path: failure count is reset to 0. One more failure now must
    // leave us at 1 (not 2), so the breaker stays closed.
    breaker.record_failure();
    assert!(
        breaker.would_allow(),
        "clean success on the OK body path must reset the failure count — \
         if `record_success` was never called, the seed failure would still \
         be live and this single new failure would trip threshold=2",
    );
}

#[tokio::test]
async fn forward_streaming_to_records_failure_on_mid_stream_drop() {
    // Streaming counterpart of the body-drop regression. Headers say 200
    // OK, then the worker drops mid-body. The breaker must observe this
    // as a failure — `bytes_stream_to_body` reads the rest of the
    // stream on a spawned pump, so the recording has to flow through
    // that pump's completion path.
    use http_body_util::BodyExt;
    use sgl_router::health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
    use sgl_router::server::error::ApiError;
    use std::sync::Arc;
    use std::time::Duration;

    let worker = crate::common::mock_worker::MockWorker::start_returning_partial_body(
        StatusCode::OK,
        b"data: hi\n\n",
    )
    .await;

    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
        threshold: std::num::NonZeroU32::new(1).unwrap(),
        cool_down: Duration::from_secs(30),
    }));

    let headers = axum::http::HeaderMap::new();
    let body = bytes::Bytes::from(b"{}".to_vec());
    let res: Result<_, ApiError> = proxy
        .forward_streaming_to(
            &worker.url,
            WireProtocol::Http1,
            ClosedConnection::Resend,
            &breaker,
            "/v1/chat/completions",
            &headers,
            body,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .await;

    let resp = res.expect("headers are 200 OK; transport-level Ok");
    // Drain the body — the pump will see the mid-flight drop and
    // surface an error chunk, then close.
    let _ = resp.into_body().collect().await;
    // After the stream drains, the breaker MUST have recorded failure.
    // Poll briefly because the pump runs on a spawned task.
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while breaker.would_allow() && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        !breaker.would_allow(),
        "stream drop must trip the breaker (threshold=1)"
    );
}

/// Client-visible contract of a streaming mid-body drop, through `build_router`.
/// This is the asymmetric half of the non-streaming case: headers were already
/// sent as 200, so the client keeps a 200 (NOT the synthesized 502 of the
/// non-streaming path), there is NO `x-router-error-code` /
/// `x-router-upstream-status`, and `responses_total` counts it as a 200 (the
/// breaker / duration metrics capture the mid-stream failure — see the breaker
/// test above).
#[tokio::test]
async fn streaming_mid_body_drop_stays_200_with_no_router_headers() {
    let worker = crate::common::mock_worker::MockWorker::start_returning_partial_body(
        StatusCode::OK,
        b"data: hi\n\n",
    )
    .await;
    let ctx = build_ctx_with_worker(&worker.url);
    let app = build_router(ctx.clone());

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(
        res.status(),
        StatusCode::OK,
        "streaming mid-drop: headers were already sent as 200, so the client keeps 200",
    );
    assert!(
        res.headers().get("x-router-error-code").is_none(),
        "a 200-then-drop stream is not router-originated — no x-router-error-code",
    );
    assert!(
        res.headers().get("x-router-upstream-status").is_none(),
        "no status was synthesized over the worker, so no x-router-upstream-status",
    );
    let _ = res.into_body().collect().await;

    let m = ctx.metrics.render();
    assert!(
        m.contains(
            r#"sgl_router_responses_total{route="/v1/chat/completions",method="POST",status_code="200"} 1"#
        ),
        "a streaming mid-drop counts as a 200 at the edge: {m}",
    );
}

#[tokio::test]
async fn forward_json_to_records_failure_on_5xx() {
    use sgl_router::health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
    use sgl_router::server::error::ApiError;
    use std::sync::Arc;
    use std::time::Duration;

    let worker = crate::common::mock_worker::MockWorker::start_returning_error(
        // 502, a genuine fault; a 500 is a per-request engine error and stays neutral.
        StatusCode::BAD_GATEWAY,
        serde_json::json!({"error": {"type": "x"}}),
    )
    .await;

    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
        threshold: std::num::NonZeroU32::new(1).unwrap(),
        cool_down: Duration::from_secs(30),
    }));

    let headers = axum::http::HeaderMap::new();
    let body = bytes::Bytes::from(b"{}".to_vec());
    let _: Result<_, ApiError> = proxy
        .forward_json_to(
            &worker.url,
            WireProtocol::Http1,
            ClosedConnection::Resend,
            &breaker,
            "/v1/chat/completions",
            &headers,
            body,
            None,
        )
        .await;

    assert!(
        !breaker.allow(),
        "one 5xx with threshold=1 should open the breaker"
    );
}

#[tokio::test]
async fn forward_json_to_rejects_when_breaker_open() {
    use sgl_router::health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
    use sgl_router::server::error::ApiError;
    use std::sync::Arc;
    use std::time::Duration;

    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
        threshold: std::num::NonZeroU32::new(1).unwrap(),
        cool_down: Duration::from_secs(30),
    }));
    breaker.record_failure(); // open immediately

    let headers = axum::http::HeaderMap::new();
    let body = bytes::Bytes::from(b"{}".to_vec());
    let res = proxy
        .forward_json_to(
            &worker.url,
            WireProtocol::Http1,
            ClosedConnection::Resend,
            &breaker,
            "/v1/chat/completions",
            &headers,
            body,
            None,
        )
        .await;

    let err = res.expect_err("breaker open → ApiError");
    match err {
        ApiError::BreakerOpen { .. } => {}
        other => panic!("expected BreakerOpen, got {other:?}"),
    }
}

/// A malformed worker URL (operator typo in `discovery.static_urls`, broken k8s
/// annotation) must surface as 503 `worker_misconfigured` (not 500
/// `internal_error`) AND trip the worker's circuit breaker so the malformed
/// worker drops out of `healthy_workers_for` and subsequent requests skip
/// it.
#[tokio::test]
async fn forward_json_to_malformed_url_returns_worker_misconfigured_and_trips_breaker() {
    use sgl_router::health::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
    use sgl_router::server::error::ApiError;
    use std::sync::Arc;
    use std::time::Duration;

    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
        threshold: std::num::NonZeroU32::new(1).unwrap(),
        cool_down: Duration::from_secs(30),
    }));

    let headers = axum::http::HeaderMap::new();
    let body = bytes::Bytes::from(b"{}".to_vec());
    let res = proxy
        .forward_json_to(
            "not-a-url",
            WireProtocol::Http1,
            ClosedConnection::Resend,
            &breaker,
            "/v1/chat/completions",
            &headers,
            body,
            None,
        )
        .await;

    let err = res.expect_err("malformed URL → ApiError");
    match &err {
        ApiError::WorkerMisconfigured { worker, .. } => {
            assert_eq!(worker, "not-a-url", "{err:?}");
        }
        other => panic!("expected WorkerMisconfigured, got {other:?}"),
    }
    assert!(
        !breaker.allow(),
        "WorkerMisconfigured must trip the breaker so the worker drops out of selection",
    );
}

/// Regression test: LoadGuard must be held for the *body* lifetime of a
/// streaming response, not just for the handler lifetime.
///
/// Before the fix, the handler dropped `_guard` as soon as it returned
/// (which happens when headers arrive), so `router_inflight_load()` was 0 while
/// the SSE pump was still relaying bytes. This test catches that bug.
#[tokio::test]
async fn streaming_load_guard_persists_for_body_lifetime() {
    let chunks: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    // Each chunk is delayed by 50ms, total ~200ms of streaming.
    let worker = crate::common::mock_worker::MockWorker::start_slow_stream(
        chunks,
        Duration::from_millis(50),
    )
    .await;

    let cfg = config_for(&worker.url);
    let registry = Arc::new(WorkerRegistry::default());
    let _ = registry.add(WorkerSpec {
        id: WorkerId("w1".into()),
        url: worker.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    });
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(TEST_TIMEOUT).unwrap());
    let ctx = Arc::new(AppContext::new(
        cfg,
        tokenizers,
        proxy,
        registry.clone(),
        policies,
    ));
    let app = build_router(ctx);

    // Grab the Worker handle so we can assert router_inflight_load().
    let w_handle: Arc<Worker> = registry
        .workers_for(&ModelId("tiny".into()))
        .into_iter()
        .next()
        .expect("worker registered");

    let body = serde_json::to_vec(&serde_json::json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    }))
    .unwrap();
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();

    let res = app.oneshot(req).await.unwrap();

    // The handler has returned (headers arrived).  Wait a moment for the
    // first chunk's delay to pass, then assert load is still held.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        w_handle.router_inflight_load() >= 1,
        "load should be >= 1 mid-stream, got {}",
        w_handle.router_inflight_load()
    );

    // Drain the entire body — this drives the SSE pump to completion.
    let _bytes = BodyExt::collect(res.into_body()).await.unwrap().to_bytes();

    // After the body is fully consumed and dropped, the guard must be
    // released.  Give the spawned task a brief moment to clean up.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        w_handle.router_inflight_load(),
        0,
        "load should be 0 after stream completes"
    );
}

/// Task A: the chat handler mints an `RouterInflightLoadGuard` from the shared
/// `RouterInflightLoadRegistry` and drops it when the request completes. The
/// non-streaming path drops the guard on handler exit; this test
/// asserts the round-trip increment → 0 across a single request.
#[tokio::test]
async fn non_streaming_active_load_increments_then_returns_to_zero() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![]).await;
    let ctx = build_ctx_with_worker(&worker.url);
    let router_inflight_load = Arc::clone(&ctx.router_inflight_load);
    let app = build_router(ctx);

    assert_eq!(
        router_inflight_load.inflight_count(),
        0,
        "registry must start with no in-flight requests",
    );

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    // Drain the body so any pending background work runs to completion.
    let _ = res.into_body().collect().await.unwrap().to_bytes();

    // The handler has returned, so the active-load guard must have
    // dropped — counters are back to zero.
    assert_eq!(
        router_inflight_load.inflight_count(),
        0,
        "active-load registry must be empty after non-streaming handler returns",
    );
    let w_id = WorkerId("w1".into());
    assert_eq!(
        router_inflight_load.prefill_load(&w_id),
        0,
        "prefill_load must decrement on response end",
    );
}

/// Task A: the streaming path holds the `RouterInflightLoadGuard` until the
/// SSE pump finishes. Mid-stream the registry shows `inflight_count >= 1`;
/// after the body drains it returns to 0. Counterpart to
/// `streaming_load_guard_persists_for_body_lifetime` — both guards must
/// live for the FULL response lifetime.
#[tokio::test]
async fn streaming_active_load_persists_for_body_lifetime() {
    let chunks: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let worker = crate::common::mock_worker::MockWorker::start_slow_stream(
        chunks,
        Duration::from_millis(50),
    )
    .await;

    let cfg = config_for(&worker.url);
    let registry = Arc::new(WorkerRegistry::default());
    let _ = registry.add(WorkerSpec {
        id: WorkerId("w1".into()),
        url: worker.url.clone(),
        mode: WorkerMode::Plain,
        model_ids: vec![ModelId("tiny".into())],
        ..Default::default()
    });
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(TEST_TIMEOUT).unwrap());
    let ctx = Arc::new(AppContext::new(cfg, tokenizers, proxy, registry, policies));
    let router_inflight_load = Arc::clone(&ctx.router_inflight_load);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();

    // The handler has returned (headers arrived). The streaming pump is
    // still running, so the registry's per-request entry must remain.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        router_inflight_load.inflight_count() >= 1,
        "registry inflight must be >= 1 mid-stream, got {}",
        router_inflight_load.inflight_count(),
    );
    let w_id = WorkerId("w1".into());
    assert!(
        router_inflight_load.prefill_load(&w_id) >= 1,
        "prefill_load must be > 0 mid-stream, got {}",
        router_inflight_load.prefill_load(&w_id),
    );

    // Drain the body — drives the SSE pump to completion.
    let _ = res.into_body().collect().await.unwrap().to_bytes();
    tokio::time::sleep(Duration::from_millis(20)).await;

    assert_eq!(
        router_inflight_load.inflight_count(),
        0,
        "registry must be empty after stream drains",
    );
    assert_eq!(
        router_inflight_load.prefill_load(&w_id),
        0,
        "prefill_load must be 0 after stream drains",
    );
}

/// Task A: a streaming client that disconnects mid-stream still drops
/// both guards. The SSE pump's `tx.send().await.is_err()` branch is what
/// triggers the drop — when the axum Body is dropped on the client side,
/// the channel receiver closes and the pump exits.
#[tokio::test]
async fn streaming_active_load_drops_on_client_disconnect() {
    // Slow stream: 4 chunks × 100 ms each. The test only reads the
    // first chunk then drops the body, simulating a client disconnect.
    let chunks: Vec<&'static str> = vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"c\"}}]}\n\n",
        "data: [DONE]\n\n",
    ];
    let worker = crate::common::mock_worker::MockWorker::start_slow_stream(
        chunks,
        Duration::from_millis(100),
    )
    .await;
    let (ctx, body) = stream_chat(&worker.url).await;
    let router_inflight_load = Arc::clone(&ctx.router_inflight_load);

    // Read one chunk to confirm the stream is live, then drop the body.
    use futures::StreamExt;
    let mut data_stream = body.into_data_stream();
    let _first = data_stream.next().await;
    drop(data_stream);

    let expected = format!(
        r#"sgl_router_stream_outcome_total{{worker_url="{}",model_id="tiny",outcome="client_disconnect"}} 1"#,
        worker.url,
    );
    wait_for_metric(&ctx, &expected).await;

    assert_eq!(
        router_inflight_load.inflight_count(),
        0,
        "client disconnect must drop the streaming pump's guards within one tick",
    );
}

/// Task D: stale-request janitor expiry surfaces as HTTP 504 with
/// `x-router-error-code: stale_request_expired`. The chat handler
/// races the upstream fetch against the janitor's per-request
/// cancellation token; when the token wins, the handler returns
/// `ApiError::StaleRequestExpired`.
///
/// Wiring: build an `AppContext` with a short
/// `stale_request_timeout` `RouterInflightLoadRegistry` + spawn a janitor
/// with sub-second cadence + dispatch to a slow upstream that takes
/// longer than the timeout. The janitor sweeps before the upstream
/// returns; cancellation fires; handler returns 504.
#[tokio::test]
async fn janitor_expiry_returns_504_stale_request_expired() {
    // Upstream that takes 2s to respond — longer than the helper's 50ms
    // stale_request_timeout, so the janitor sweeps before it answers.
    let worker =
        crate::common::mock_worker::MockWorker::start_hanging(Duration::from_secs(2)).await;
    let (ctx, _janitor) = build_ctx_with_janitor(&worker.url);
    let app = build_router(ctx);

    let res = app
        .oneshot(cancellation::request(serde_json::json!({})))
        .await
        .unwrap();
    assert_eq!(
        res.status(),
        StatusCode::GATEWAY_TIMEOUT,
        "stale-request expiry must surface as 504",
    );
    assert_eq!(
        res.headers()
            .get("x-router-error-code")
            .and_then(|v| v.to_str().ok()),
        Some("stale_request_expired"),
        "504 response must carry x-router-error-code: stale_request_expired",
    );
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let body_str = String::from_utf8_lossy(&body);
    assert!(
        body_str.contains("\"code\":\"stale_request_expired\""),
        "504 body must encode the same code in the JSON envelope: {body_str}",
    );

    assert_engine_abort(&worker).await;
}

#[tokio::test]
async fn janitor_expiry_aborts_before_headers_and_mid_stream() {
    use crate::common::mock_worker::MockWorker;
    for before_headers in [true, false] {
        let worker = if before_headers {
            MockWorker::start_hanging(Duration::from_secs(2)).await
        } else {
            MockWorker::start_slow_stream(vec!["data: a\n\n"], Duration::from_secs(2)).await
        };
        let (ctx, _janitor) = build_ctx_with_janitor(&worker.url);
        let response = build_router(ctx)
            .oneshot(cancellation::request(serde_json::json!({"stream":true})))
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            if before_headers {
                StatusCode::GATEWAY_TIMEOUT
            } else {
                StatusCode::OK
            }
        );
        let result = response.into_body().collect().await;
        assert_eq!(result.is_ok(), before_headers);
        assert_engine_abort(&worker).await;
    }
}

async fn assert_engine_abort(worker: &crate::common::mock_worker::MockWorker) {
    tokio::time::timeout(TEST_TIMEOUT, async {
        while worker.abort_log.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let forwarded: serde_json::Value =
        serde_json::from_slice(worker.captured.lock().unwrap().last_body.as_ref().unwrap())
            .unwrap();
    assert_eq!(
        *worker.abort_log.lock().unwrap(),
        vec![serde_json::json!({"rid":forwarded["rid"], "abort_all":false})]
    );
}

/// Task A: a non-streaming request that errors out (upstream
/// unreachable) still drops the active-load guard. The handler's normal
/// return path is the only drop point — confirming the guard is on the
/// stack (not inside a long-lived future) is what this test pins.
#[tokio::test]
async fn non_streaming_error_path_drops_active_load_guard() {
    // Dead upstream — first connect attempt fails fast.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);

    let ctx = build_ctx_with_worker(&dead_url);
    let router_inflight_load = Arc::clone(&ctx.router_inflight_load);
    let app = build_router(ctx);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_vec(&serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::BAD_GATEWAY);

    // Drain so any drop-on-body-end work runs.
    let _ = res.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        router_inflight_load.inflight_count(),
        0,
        "error path must drop the active-load guard",
    );
}

fn has_metric_line(metrics: &str, expected: &str) -> bool {
    metrics.lines().any(|line| line == expected)
}

/// Send a streaming request and wait for the expected metric.
async fn stream_chat_and_render(
    worker_url: &str,
    expected_metric: &str,
) -> (Arc<AppContext>, String) {
    let (ctx, body) = stream_chat(worker_url).await;
    body.collect().await.unwrap();
    let metrics = wait_for_metric(&ctx, expected_metric).await;
    (ctx, metrics)
}

async fn stream_chat(worker_url: &str) -> (Arc<AppContext>, Body) {
    let ctx = build_ctx_with_worker(worker_url);
    let app = build_router(ctx.clone());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    (ctx, res.into_body())
}

async fn wait_for_metric(ctx: &AppContext, expected_metric: &str) -> String {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        let metrics = ctx.metrics.render();
        if has_metric_line(&metrics, expected_metric) {
            return metrics;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for `{expected_metric}`; got:\n{metrics}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A post-200 SSE error event is classified without affecting routing health.
#[tokio::test]
async fn streaming_error_event_records_outcome_without_tripping_breaker() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
        "data: {\"error\": {\"message\": \"The request queue is full.\", \"code\": 503}}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let expected = format!(
        r#"sgl_router_stream_outcome_total{{worker_url="{}",model_id="tiny",outcome="stream_error_event"}} 1"#,
        worker.url,
    );
    let (ctx, metrics) = stream_chat_and_render(&worker.url, &expected).await;
    assert!(has_metric_line(
        &metrics,
        r#"sgl_router_responses_total{route="/v1/chat/completions",method="POST",status_code="200"} 1"#
    ));
    assert!(
        ctx.registry
            .all()
            .iter()
            .all(|worker| worker.breaker.would_allow()),
        "SSE error event must not trip the circuit breaker",
    );
}

#[tokio::test]
async fn streaming_clean_completion_records_ok() {
    let worker = crate::common::mock_worker::MockWorker::start(vec![
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
        "data: [DONE]\n\n",
    ])
    .await;
    let expected = format!(
        r#"sgl_router_stream_outcome_total{{worker_url="{}",model_id="tiny",outcome="ok"}} 1"#,
        worker.url,
    );
    stream_chat_and_render(&worker.url, &expected).await;
}

#[tokio::test]
async fn streaming_error_event_then_transport_failure_records_upstream_error() {
    prime_tracing_callsites();
    let buf = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(VecWriter(buf.clone()))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let worker = crate::common::mock_worker::MockWorker::start_returning_partial_body(
        StatusCode::OK,
        b"data: {\"error\": {\"code\": 503}}\n\n",
    )
    .await;
    let (ctx, body) = stream_chat(&worker.url).await;
    assert!(body.collect().await.is_err());
    let expected = format!(
        r#"sgl_router_stream_outcome_total{{worker_url="{}",model_id="tiny",outcome="upstream_error"}} 1"#,
        worker.url,
    );
    wait_for_metric(&ctx, &expected).await;

    let logs = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    let error_line = logs
        .lines()
        .find(|line| line.contains("upstream stream error"))
        .unwrap_or_else(|| panic!("no upstream-error log line; captured:\n{logs}"));
    assert!(
        error_line.contains("WARN") && error_line.contains("sgl_router::proxy"),
        "upstream stream error must emit a proxy WARN line: {error_line}",
    );
    let engine_rid = error_line
        .split("engine_rid=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .unwrap_or("");
    assert!(
        error_line.contains(&format!(r#"worker="{}""#, worker.url))
            && engine_rid.len() == 32
            && engine_rid.chars().all(|c| c.is_ascii_hexdigit()),
        "the upstream-error WARN line must name the worker and engine_rid: {error_line}",
    );
    assert!(
        !error_line.contains("idle_timeout="),
        "upstream stream errors must not log an idle timeout value: {error_line}",
    );
}

#[tokio::test]
async fn streaming_idle_timeout_records_its_own_outcome_and_logs_it() {
    prime_tracing_callsites();
    let buf = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(VecWriter(buf.clone()))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let worker = crate::common::mock_worker::MockWorker::start_slow_stream(
        vec!["data: {\"choices\":[{\"delta\":{\"content\":\"late\"}}]}\n\n"],
        Duration::from_millis(200),
    )
    .await;
    let proxy = Proxy::new(TEST_TIMEOUT)
        .unwrap()
        .with_stream_idle_timeout(Duration::from_millis(50));
    let ctx = build_ctx_with_worker_and_proxy(&worker.url, proxy);
    let app = build_router(ctx.clone());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string(),
        ))
        .unwrap();

    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let err = res.into_body().collect().await.unwrap_err();
    assert!(
        err.to_string().contains("idle timeout"),
        "the stream must end with the idle-timeout error: {err}",
    );
    let expected = format!(
        r#"sgl_router_stream_outcome_total{{worker_url="{}",model_id="tiny",outcome="idle_timeout"}} 1"#,
        worker.url,
    );
    wait_for_metric(&ctx, &expected).await;

    let logs = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    let timeout_line = logs
        .lines()
        .find(|line| line.contains("upstream stream idle timeout"))
        .unwrap_or_else(|| panic!("no idle-timeout log line; captured:\n{logs}"));
    assert!(
        timeout_line.contains("WARN") && timeout_line.contains("sgl_router::proxy"),
        "idle timeout must emit a proxy WARN line: {timeout_line}",
    );
    let forwarded: serde_json::Value =
        serde_json::from_slice(worker.captured.lock().unwrap().last_body.as_ref().unwrap())
            .unwrap();
    let engine_rid = forwarded["rid"].as_str().expect("forwarded request rid");
    assert!(
        timeout_line.contains(&format!(r#"worker="{}""#, worker.url))
            && timeout_line.contains(&format!(r#"engine_rid="{engine_rid}""#))
            && timeout_line.contains("idle_timeout=Some(50ms)"),
        "the idle-timeout WARN line must name the worker, engine_rid, and timeout: {timeout_line}",
    );
    assert!(
        !timeout_line.contains("path="),
        "the idle-timeout WARN line must use engine_rid instead of path: {timeout_line}",
    );
}
