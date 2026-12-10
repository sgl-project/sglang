// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Distributed tracing end to end, in a binary of its own: the OpenTelemetry
//! pipeline is process-wide, so it is installed once here.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Request};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Json;
use opentelemetry_proto::tonic::collector::trace::v1::trace_service_server::TraceServiceServer;
use opentelemetry_proto::tonic::collector::trace::v1::{
    trace_service_server::TraceService, ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use opentelemetry_proto::tonic::trace::v1::{ResourceSpans, Span};
use sgl_router::config::{
    Config, DiscoveryBackend, InflightLoadConfig, ModelConfig, ObservabilityConfig, PolicyKind,
    ProxyConfig, ServerConfig, StaticUrlsDiscoveryConfig, TraceConfig,
};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults as build_policy_registry;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::telemetry::Telemetry;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Request as GrpcRequest, Response as GrpcResponse, Status};
use tower::ServiceExt;

const CALLER_TRACE_ID: &str = "0af7651916cd43dd8448eb211c80319c";
const CALLER_SPAN_ID: &str = "b7ad6b7169203331";

#[derive(Clone, Default)]
struct Collector(Arc<Mutex<Vec<ResourceSpans>>>);

#[tonic::async_trait]
impl TraceService for Collector {
    async fn export(
        &self,
        request: GrpcRequest<ExportTraceServiceRequest>,
    ) -> Result<GrpcResponse<ExportTraceServiceResponse>, Status> {
        self.0
            .lock()
            .unwrap()
            .extend(request.into_inner().resource_spans);
        Ok(GrpcResponse::new(ExportTraceServiceResponse::default()))
    }
}

impl Collector {
    fn spans(&self) -> Vec<Span> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .flat_map(|resource| resource.scope_spans.iter())
            .flat_map(|scope| scope.spans.iter())
            .cloned()
            .collect()
    }
}

/// Hex ids as the OTLP wire format carries them.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Default)]
struct Worker {
    traceparent: Mutex<Option<String>>,
}

async fn worker(State(state): State<Arc<Worker>>, headers: HeaderMap) -> Response {
    *state.traceparent.lock().unwrap() = headers
        .get("traceparent")
        .map(|v| v.to_str().unwrap().to_owned());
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

async fn start_worker() -> (String, Arc<Worker>) {
    let state = Arc::new(Worker::default());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let router = axum::Router::new()
        .route("/v1/chat/completions", post(worker))
        .with_state(Arc::clone(&state));
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (url, state)
}

async fn start_collector() -> (String, Collector) {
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

fn config(worker_url: String) -> Config {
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
        },
        discovery: DiscoveryBackend::StaticUrls(StaticUrlsDiscoveryConfig {
            urls: vec![worker_url],
        }),
        proxy: ProxyConfig::default(),
        router_inflight_load: InflightLoadConfig::default(),
    }
}

async fn chat(app: axum::Router, path: &str, traceparent: Option<&str>) -> (u16, String) {
    let mut request = Request::post(path).header("content-type", "application/json");
    if let Some(traceparent) = traceparent {
        request = request.header("traceparent", traceparent);
    }
    let body = serde_json::to_vec(&serde_json::json!({
        "model": "tiny", "messages": [{"role": "user", "content": "hi"}]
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

#[tokio::test]
async fn exported_spans_join_the_callers_trace_and_reach_the_worker() {
    let (collector_url, collector) = start_collector().await;
    let telemetry = Telemetry::init(
        "warn",
        sgl_router::config::LogFormat::Text,
        &TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some(collector_url),
            trace_sampler_ratio: Some(1.0),
        },
    )
    .unwrap();

    let (worker_url, worker) = start_worker().await;
    let cfg = config(worker_url.clone());
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add(WorkerSpec {
            id: WorkerId("w1".into()),
            url: worker_url,
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        })
        .unwrap();
    let policies = Arc::new(build_policy_registry(&cfg).unwrap());
    let proxy = Arc::new(Proxy::new(Duration::from_secs(5)).unwrap());
    let app = build_router(Arc::new(AppContext::new(
        cfg, tokenizers, proxy, registry, policies,
    )));

    let (status, body) = chat(
        app.clone(),
        "/v1/chat/completions",
        Some(&format!("00-{CALLER_TRACE_ID}-{CALLER_SPAN_ID}-01")),
    )
    .await;
    assert_eq!(status, 200, "{body}");

    // The worker's spans continue the router's, under the router's dispatch.
    let traceparent = worker
        .traceparent
        .lock()
        .unwrap()
        .clone()
        .expect("the worker was called");
    let fields: Vec<_> = traceparent.split('-').collect();
    assert_eq!(fields.len(), 4, "{traceparent}");
    assert_eq!(fields[0], "00");
    assert_eq!(fields[1], CALLER_TRACE_ID, "{traceparent}");
    assert_eq!(fields[3], "01", "a sampled caller stays sampled");

    // An infra path is not traced.
    let response = app
        .clone()
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    // A request without inbound context starts its own trace.
    let (status, _) = chat(app, "/v1/chat/completions", None).await;
    assert_eq!(status, 200);

    telemetry.shutdown().await;
    let spans = collector.spans();
    let http: Vec<_> = spans
        .iter()
        .filter(|span| span.name == "router.http")
        .collect();
    assert_eq!(http.len(), 2, "one request span per chat completion");

    let traced = http
        .iter()
        .find(|span| hex(&span.trace_id) == CALLER_TRACE_ID)
        .expect("the caller's trace is continued");
    assert_eq!(hex(&traced.parent_span_id), CALLER_SPAN_ID);
    let dispatch: Vec<_> = spans
        .iter()
        .filter(|span| span.name == "router.dispatch")
        .collect();
    assert_eq!(dispatch.len(), 2);
    assert!(
        dispatch
            .iter()
            .any(|span| span.parent_span_id == traced.span_id),
        "the dispatch span must be the HTTP span's child"
    );
    // The worker's parent is the span the request was sent under.
    let worker_parent = fields[2].to_string();
    assert!(
        spans.iter().any(|span| hex(&span.span_id) == worker_parent),
        "the worker's parent must be a span the router exported"
    );

    let trace_ids: HashSet<String> = http.iter().map(|span| hex(&span.trace_id)).collect();
    assert_eq!(
        trace_ids.len(),
        2,
        "a request without inbound context starts its own trace: {trace_ids:?}"
    );
    let names: HashSet<String> = spans.iter().map(|span| span.name.clone()).collect();
    assert!(
        !names.contains("router.prefill"),
        "a plain request has no prefill: {names:?}"
    );
}
