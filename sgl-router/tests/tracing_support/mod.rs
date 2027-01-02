// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The harness of the tracing tests: a mock worker, a request helper, an OTLP
//! collector per transport and span readers. Each tracing test binary includes
//! this file, as the OpenTelemetry pipeline allows one configuration a process.

#![allow(dead_code)]

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, Request};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Json;
use bytes::Bytes;
use futures::stream;
use opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::TraceServiceServer;
use opentelemetry_proto::tonic::collector::trace::v1::{
    trace_service_server::TraceService, ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use opentelemetry_proto::tonic::common::v1::any_value::Value as AnyValue;
use opentelemetry_proto::tonic::trace::v1::{ResourceSpans, Span};
use prost::Message as _;
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig,
};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Request as GrpcRequest, Response as GrpcResponse, Status};
use tower::ServiceExt;

/// What each export arrived as: its `Content-Type` and the spans decoded from
/// its body, in the order received.
#[derive(Clone, Default)]
pub struct Collector(Arc<Mutex<CollectorState>>);

#[derive(Default)]
struct CollectorState {
    content_types: Mutex<Vec<String>>,
    spans: Mutex<Vec<ResourceSpans>>,
}

impl Collector {
    pub fn content_types(&self) -> Vec<String> {
        self.0.lock().unwrap().content_types.lock().unwrap().clone()
    }

    pub fn spans(&self) -> Vec<Span> {
        self.0
            .lock()
            .unwrap()
            .spans
            .lock()
            .unwrap()
            .iter()
            .flat_map(|resource| resource.scope_spans.iter())
            .flat_map(|scope| scope.spans.iter())
            .cloned()
            .collect()
    }
}

#[tonic::async_trait]
impl TraceService for Collector {
    async fn export(
        &self,
        request: GrpcRequest<ExportTraceServiceRequest>,
    ) -> Result<GrpcResponse<ExportTraceServiceResponse>, Status> {
        let (metadata, _, request) = request.into_parts();
        self.0
            .lock()
            .unwrap()
            .spans
            .lock()
            .unwrap()
            .extend(request.resource_spans);
        self.0.lock().unwrap().content_types.lock().unwrap().push(
            metadata
                .get("content-type")
                .map(|value| value.to_str().unwrap().to_owned())
                .unwrap_or_default(),
        );
        Ok(GrpcResponse::new(ExportTraceServiceResponse::default()))
    }
}

/// An OTLP/gRPC collector listening on `http://127.0.0.1:<port>`.
pub async fn start_grpc_collector() -> (String, Collector) {
    let collector = Collector::default();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let service = TraceServiceServer::new(collector.clone());
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });
    (url, collector)
}

/// An OTLP/HTTP collector on `/v1/traces`.
pub async fn start_http_collector() -> (String, Collector) {
    let collector = Collector::default();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let received = collector.clone();
    let router = axum::Router::new().route(
        "/v1/traces",
        post(move |headers: HeaderMap, body: Bytes| {
            let received = received.clone();
            async move {
                let content_type = headers
                    .get(header::CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                received.record(&content_type, &body);
                axum::http::StatusCode::OK
            }
        }),
    );
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (url, collector)
}

impl Collector {
    /// Keeps an OTLP/HTTP export; a body that is not protobuf is kept as no
    /// spans, which the test's span assertions then fail on.
    fn record(&self, content_type: &str, body: &[u8]) {
        let state = self.0.lock().unwrap();
        state
            .content_types
            .lock()
            .unwrap()
            .push(content_type.to_owned());
        let request = ExportTraceServiceRequest::decode(body);
        state.spans.lock().unwrap().extend(
            request
                .map(|request| request.resource_spans)
                .unwrap_or_default(),
        );
    }
}

/// Hex ids as the OTLP wire format carries them.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Default)]
pub struct Worker {
    pub traceparent: Mutex<Option<String>>,
    pub baggage: Mutex<Option<String>>,
    /// The `rid` of each engine request the router asked to cancel.
    pub aborts: Mutex<Vec<String>>,
    /// Ends the requests that hang.
    pub unhang: Notify,
    /// How many of the next requests send their headers and then no byte
    /// until [`Worker::unhang`] is notified.
    pub hang: AtomicUsize,
    /// How many of the next requests answer 500.
    pub fail: AtomicUsize,
    /// How many of the next requests answer 400.
    pub reject: AtomicUsize,
}

/// A chat completion, as a server-sent event stream when asked to stream.
/// `"hold": true` is a stream that sends its headers and then no event.
async fn worker(State(state): State<Arc<Worker>>, headers: HeaderMap, body: Bytes) -> Response {
    let header = |name: &str| {
        headers
            .get(name)
            .map(|value| value.to_str().unwrap().to_owned())
    };
    *state.traceparent.lock().unwrap() = header("traceparent");
    *state.baggage.lock().unwrap() = header("baggage");
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
    if state
        .hang
        .fetch_update(SeqCst, SeqCst, |left| left.checked_sub(1))
        .is_ok()
    {
        let unhang = Arc::clone(&state);
        let body = stream::once(async move {
            unhang.unhang.notified().await;
            Err::<Bytes, std::io::Error>(std::io::Error::other("unhung"))
        });
        return (
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(body),
        )
            .into_response();
    }
    if state
        .fail
        .fetch_update(SeqCst, SeqCst, |left| left.checked_sub(1))
        .is_ok()
    {
        return (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": "failed as asked"})),
        )
            .into_response();
    }
    if state
        .reject
        .fetch_update(SeqCst, SeqCst, |left| left.checked_sub(1))
        .is_ok()
    {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "rejected as asked"})),
        )
            .into_response();
    }
    if body["stream"] == true {
        let chunk = |delta: serde_json::Value, finish: Option<&str>| {
            serde_json::json!({
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "tiny",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
            })
        };
        let events = [
            chunk(serde_json::json!({"content": "ok"}), None),
            chunk(serde_json::json!({}), Some("stop")),
        ]
        .map(|event| format!("data: {event}\n\n"));
        return (
            [(header::CONTENT_TYPE, "text/event-stream")],
            format!("{}data: [DONE]\n\n", events.join("")),
        )
            .into_response();
    }
    Json(serde_json::json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "tiny",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }]
    }))
    .into_response()
}

async fn abort(State(state): State<Arc<Worker>>, body: Bytes) -> axum::http::StatusCode {
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    state
        .aborts
        .lock()
        .unwrap()
        .push(body["rid"].as_str().unwrap().into());
    axum::http::StatusCode::OK
}

pub async fn start_worker() -> (String, Arc<Worker>) {
    let state = Arc::new(Worker::default());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = axum::Router::new()
        .route("/v1/chat/completions", post(worker))
        .route("/abort_request", post(abort))
        .with_state(Arc::clone(&state));
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (url, state)
}

pub fn config(worker_url: String) -> Config {
    Config {
        server: ServerConfig::default(),
        observability: ObservabilityConfig::default(),
        model: ModelConfig {
            aliases: Vec::new(),
            id: "tiny".into(),
            tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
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
            hf_chat_template_name: None,
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec![worker_url],
        }),
        proxy: ProxyConfig {
            max_attempts: NonZeroU32::new(2).unwrap(),
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        },
        router_inflight_load: InflightLoadConfig::default(),
    }
}

/// The router serving `cfg`, its workers already in `registry`.
pub fn router(
    cfg: Config,
    registry: Arc<sgl_router::workers::WorkerRegistry>,
) -> (
    Arc<sgl_router::server::app_context::AppContext>,
    axum::Router,
) {
    let tokenizers =
        Arc::new(sgl_router::tokenizer::TokenizerRegistry::load_from_config(&cfg).unwrap());
    let policies =
        Arc::new(sgl_router::policies::factory::build_registry_with_defaults(&cfg).unwrap());
    let proxy = Arc::new(sgl_router::proxy::Proxy::new(std::time::Duration::from_secs(5)).unwrap());
    let ctx = Arc::new(sgl_router::server::app_context::AppContext::new(
        cfg, tokenizers, proxy, registry, policies,
    ));
    let app = sgl_router::server::app::build_router(ctx.clone());
    (ctx, app)
}

pub async fn chat(
    app: axum::Router,
    headers: &[(&'static str, String)],
    stream: bool,
) -> (u16, String) {
    let mut request =
        Request::post("/v1/chat/completions").header("content-type", "application/json");
    for (name, value) in headers {
        request = request.header(*name, value);
    }
    let body = serde_json::to_vec(&serde_json::json!({
        "model": "tiny", "messages": [{"role": "user", "content": "hi"}], "stream": stream
    }))
    .unwrap();
    let response = app
        .oneshot(request.body(Body::from(body)).unwrap())
        .await
        .unwrap();
    let status = response.status().as_u16();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// `POST path` with `body`, and the response body read to its end.
pub async fn post_json(app: axum::Router, path: &str, body: serde_json::Value) -> (u16, String) {
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

/// The spans a request leaves open are closed by the server's tasks shortly
/// after its body was read; a shutdown drops the spans not closed by then.
pub async fn settle_open_spans() {
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
}

pub fn string_attribute<'a>(span: &'a Span, key: &str) -> Option<&'a str> {
    match attribute(span, key)?.value.as_ref()?.value.as_ref()? {
        AnyValue::StringValue(value) => Some(value.as_str()),
        _ => None,
    }
}

pub fn int_attribute(span: &Span, key: &str) -> Option<i64> {
    match attribute(span, key)?.value.as_ref()?.value.as_ref()? {
        AnyValue::IntValue(value) => Some(*value),
        _ => None,
    }
}

pub fn attribute<'a>(
    span: &'a Span,
    key: &str,
) -> Option<&'a opentelemetry_proto::tonic::common::v1::KeyValue> {
    span.attributes.iter().find(|kv| kv.key == key)
}
