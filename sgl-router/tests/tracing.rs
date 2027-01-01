// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Distributed tracing end to end, in a binary of its own: the OpenTelemetry
//! pipeline is process-wide, so it is installed once here.

#[path = "proxy/common/grpc_engine.rs"]
mod grpc_engine;
#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    chat, config, hex, int_attribute, post_json, router, settle_open_spans, start_grpc_collector,
    start_worker, string_attribute,
};
use axum::body::Body;
use axum::http::Request;
use futures::stream::{self, StreamExt};
use grpc_engine::MockEngine;
use opentelemetry_proto::tonic::trace::v1::span::SpanKind;
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use opentelemetry_proto::tonic::trace::v1::Span;
use sgl_router::config::TraceConfig;
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::{EngineProfile, WorkerRegistry};
use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;
use sglang_api_types::api::v1::{self as proto, generate_stream_item};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tower::ServiceExt;

const CALLER_TRACE_ID: &str = "0af7651916cd43dd8448eb211c80319c";
const CALLER_SPAN_ID: &str = "b7ad6b7169203331";

#[tokio::test]
async fn exported_spans_join_the_callers_trace_and_reach_the_worker() {
    let (collector_url, collector) = start_grpc_collector().await;
    let telemetry = Telemetry::init(
        "warn",
        sgl_router::config::LogFormat::Text,
        &TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some(collector_url),
            trace_sampler_ratio: Some(1.0),
            trace_level: Some(sgl_router::config::TraceLevel::All),
            otlp_traces_protocol: Some(sgl_router::config::OtlpProtocol::Grpc),
        },
    )
    .unwrap();

    let (worker_url, worker) = start_worker().await;
    let mut cfg = config(worker_url.clone());
    // A chat template, which counting the tokens of a `/v1/messages` request
    // renders the request with.
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = dir.path().join("tokenizer.json");
    std::fs::copy("tests/fixtures/tiny_tokenizer.json", &tokenizer).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({
            "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
        })
        .to_string(),
    )
    .unwrap();
    cfg.model.tokenizer_path = Some(tokenizer.to_str().unwrap().into());
    // The same mock worker, answering `Generate` over gRPC as well.
    let grpc_port = MockEngine::default()
        .stream(
            "Generate",
            |_request: tonic::Request<proto::GenerateRequest>| {
                let frame = proto::GenerateStreamItem {
                    item: Some(generate_stream_item::Item::Frame(proto::GenerateResponse {
                        text: "ok".into(),
                        meta_info: Some(proto::GenerateMetaInfo {
                            finish_reason: Some(proto::FinishReason::stop(None)),
                            ..Default::default()
                        }),
                        ..Default::default()
                    })),
                };
                stream::iter([Ok(frame)]).boxed()
            },
        )
        .start()
        .await;
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add_with_cb(
            WorkerSpec {
                id: WorkerId("w1".into()),
                url: worker_url.clone(),
                mode: WorkerMode::Plain,
                model_ids: vec![ModelId("tiny".into())],
                ..Default::default()
            },
            None,
            EngineProfile {
                protocol: Default::default(),
                dp_ranks: 1,
                openai: None,
                grpc_port: Some(grpc_port),
                supports_inline_system: false,
                prefill_answers_alone: false,
                media_url_policy: None,
                modality_support: Default::default(),
                server_info_missing: false,
            },
        )
        .unwrap();
    let (ctx, app) = router(cfg, registry.clone());

    let headers = [
        (
            "traceparent",
            format!("00-{CALLER_TRACE_ID}-{CALLER_SPAN_ID}-01"),
        ),
        ("baggage", "user=alice".to_owned()),
    ];
    let (status, body) = chat(app.clone(), &headers, true).await;
    assert_eq!(status, 200, "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");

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
    assert_eq!(
        worker.baggage.lock().unwrap().as_deref(),
        Some("user=alice"),
        "the caller's baggage reaches the worker"
    );

    // An infra path is not traced.
    let response = app
        .clone()
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    // A request without inbound context starts its own trace.
    let (status, _) = chat(app.clone(), &[], false).await;
    assert_eq!(status, 200);

    // A stream the caller drops once its headers arrived: the router asks the
    // worker to cancel the engine request.
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
                "hold": true,
            })
            .to_string(),
        ))
        .unwrap();
    let stream = app.clone().oneshot(request).await.unwrap();
    assert_eq!(stream.status().as_u16(), 200);
    drop(stream);

    // The APIs the router converts to chat completions and back.
    let (status, body) = post_json(
        app.clone(),
        "/v1/responses",
        serde_json::json!({"model": "tiny", "input": "reply OK"}),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let (status, _) = post_json(
        app.clone(),
        "/v1/responses",
        serde_json::json!({"model": "tiny", "input": "reply OK", "stream": true}),
    )
    .await;
    assert_eq!(status, 200);
    let (status, body) = post_json(
        app.clone(),
        "/v1/messages",
        serde_json::json!({
            "model": "tiny",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = post_json(
        app.clone(),
        "/v1/messages/count_tokens",
        serde_json::json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, 200, "{body}");

    // The native gRPC API.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(sgl_router::server::grpc::serve(
        listener,
        ctx,
        std::future::pending(),
    ));
    let mut grpc = SglangServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap();
    let generate = proto::GenerateRequest {
        input_ids: Some(proto::TokenIdsOrList {
            value: Some(proto::token_ids_or_list::Value::One(proto::TokenIds {
                ids: vec![1, 2, 3],
            })),
        }),
        ..Default::default()
    };
    grpc.generate(generate).await.unwrap();
    // The cancel request leaves once the dropped stream's request is released.
    let deadline = Instant::now() + Duration::from_secs(5);
    while worker.aborts.lock().unwrap().is_empty() {
        assert!(
            Instant::now() < deadline,
            "the worker was never asked to cancel"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // A worker that cannot be reached: a dispatch sent there fails and the
    // request succeeds on its retry.
    let unreachable = {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        format!("http://{}", listener.local_addr().unwrap())
    };
    registry
        .add(WorkerSpec {
            id: WorkerId("w2".into()),
            url: unreachable,
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        })
        .unwrap();
    for _ in 0..2 {
        let (status, body) = chat(app.clone(), &[], false).await;
        assert_eq!(status, 200, "{body}");
    }

    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    let http: Vec<_> = spans
        .iter()
        .filter(|span| span.name == "router.http")
        .collect();
    assert_eq!(
        http.len(),
        9,
        "one request span per request: the traced and the plain chat completions, the dropped stream, two retries, two responses requests, a messages request and a token count: {:?}",
        http.iter().map(|span| string_attribute(span, "url.path")).collect::<Vec<_>>()
    );

    let traced = http
        .iter()
        .copied()
        .find(|span| hex(&span.trace_id) == CALLER_TRACE_ID)
        .expect("the caller's trace is continued");
    assert_eq!(hex(&traced.parent_span_id), CALLER_SPAN_ID);
    // The worker's parent is the span the request was sent under.
    assert!(
        spans.iter().any(|span| hex(&span.span_id) == fields[2]),
        "the worker's parent must be a span the router exported"
    );
    // The request without inbound context, made before the unreachable
    // worker was added, is the earliest root of another trace.
    let plain = http
        .iter()
        .copied()
        .filter(|span| hex(&span.trace_id) != CALLER_TRACE_ID)
        .min_by_key(|span| span.start_time_unix_nano)
        .expect("the untraced request is exported");
    assert_ne!(
        hex(&plain.trace_id),
        CALLER_TRACE_ID,
        "a request without inbound context starts its own trace"
    );

    // Every stage of these two requests is exported under its root span, and
    // only once per request.
    for root in [traced, plain] {
        for stage in ["router.prepare", "router.select", "router.dispatch"] {
            let exported = spans
                .iter()
                .filter(|span| span.name == stage && span.parent_span_id == root.span_id)
                .count();
            assert_eq!(exported, 1, "{stage}: one per request");
        }
    }
    assert!(
        !spans
            .iter()
            .any(|span| matches!(span.name.as_str(), "router.prefill" | "router.decode_admit")),
        "a plain request has no prefill and no decode admission"
    );
    // The requests made once the unreachable worker was registered: every
    // dispatch sent there was answered nothing, so it records no status code
    // and is an error, and each is followed by exactly one retry that
    // succeeds.
    let failed: Vec<_> = spans
        .iter()
        .filter(|span| {
            span.name == "router.dispatch"
                && span.status.as_ref().map(|status| status.code) == Some(StatusCode::Error as i32)
        })
        .collect();
    assert!(
        !failed.is_empty() && failed.len() <= 2,
        "at most the two last requests can fail: {:?}",
        failed
    );
    for failed in &failed {
        assert_eq!(
            int_attribute(failed, "http.response.status_code"),
            None,
            "the worker answered no status"
        );
        assert_ne!(failed.parent_span_id, traced.span_id);
        assert_ne!(failed.parent_span_id, plain.span_id);
        assert!(
            spans.iter().any(|span| {
                span.name == "router.dispatch"
                    && span.trace_id == failed.trace_id
                    && span.span_id != failed.span_id
                    && int_attribute(span, "http.response.status_code") == Some(200)
            }),
            "the attempt after a failed one succeeds"
        );
    }
    let retries = spans
        .iter()
        .filter(|span| int_attribute(span, "sgl_router.select.attempt") == Some(1))
        .count();
    assert_eq!(retries, failed.len(), "one retry per failed dispatch");

    let by_name = |name: &str| {
        spans
            .iter()
            .find(|span| span.name == name && span.parent_span_id == traced.span_id)
            .unwrap_or_else(|| panic!("no {name} span under the traced request"))
    };
    assert_eq!(
        string_attribute(by_name("router.prepare"), "sgl_router.endpoint"),
        Some("/v1/chat/completions")
    );
    assert!(
        int_attribute(by_name("router.prepare"), "sgl_router.request.input_tokens")
            .is_some_and(|tokens| tokens > 0),
        "the prompt is tokenized"
    );
    let select = by_name("router.select");
    assert_eq!(
        string_attribute(select, "sgl_router.policy"),
        Some("round_robin")
    );
    assert_eq!(int_attribute(select, "sgl_router.select.attempt"), Some(0));
    let dispatch = by_name("router.dispatch");
    assert_eq!(
        string_attribute(dispatch, "sgl_router.worker.url"),
        Some(worker_url.as_str())
    );
    // The client span names the call it makes.
    assert_eq!(
        string_attribute(dispatch, "http.request.method"),
        Some("POST")
    );
    assert_eq!(
        string_attribute(dispatch, "url.full"),
        Some(format!("{worker_url}/v1/chat/completions").as_str())
    );
    assert_eq!(
        string_attribute(dispatch, "server.address"),
        Some("127.0.0.1")
    );
    assert_eq!(
        int_attribute(dispatch, "server.port"),
        worker_url
            .rsplit_once(':')
            .and_then(|(_, port)| port.parse().ok())
    );
    // The server span names the scheme its request arrived with.
    assert_eq!(string_attribute(traced, "url.scheme"), Some("http"));
    assert_eq!(string_attribute(traced, "url.query"), None);

    // The root span is the request's; the worker calls are client spans.
    assert_eq!(traced.kind, SpanKind::Server as i32);
    assert_eq!(by_name("router.dispatch").kind, SpanKind::Client as i32);
    assert_eq!(by_name("router.select").kind, SpanKind::Internal as i32);

    // A stream reports when its first token arrived; a plain response has none.
    let ttft = int_attribute(traced, "sgl_router.time_to_first_token_ms");
    assert!(
        ttft.is_some_and(|ms| ms < 60_000),
        "the streamed request reports TTFT: {ttft:?}"
    );
    assert_eq!(
        int_attribute(plain, "sgl_router.time_to_first_token_ms"),
        None,
        "a non-streaming response has no first token"
    );
    // A stream that ended well says so, and one the caller dropped is an error.
    assert_eq!(
        string_attribute(traced, "sgl_router.stream.outcome"),
        Some("ok")
    );
    let error = StatusCode::Error as i32;
    assert_ne!(
        traced.status.as_ref().map(|status| status.code),
        Some(error),
        "a stream that ended well is not an error"
    );

    // The request that cancels the dropped stream's engine request is a client
    // span of that request, sent after its dispatch.
    let aborts = worker.aborts.lock().unwrap().clone();
    assert_eq!(aborts.len(), 1, "the worker was asked to cancel once");
    let abort = spans
        .iter()
        .find(|span| {
            span.name == "router.abort"
                && string_attribute(span, "sgl_router.worker.url") == Some(worker_url.as_str())
        })
        .expect("the cancel request is exported");
    assert_eq!(abort.kind, SpanKind::Client as i32);
    assert_eq!(
        string_attribute(abort, "sgl_router.request.rid"),
        Some(aborts[0].as_str())
    );
    assert_eq!(string_attribute(abort, "http.request.method"), Some("POST"));
    assert_eq!(
        string_attribute(abort, "url.full"),
        Some(format!("{worker_url}/abort_request").as_str())
    );
    let dropped = http
        .iter()
        .copied()
        .find(|span| span.trace_id == abort.trace_id)
        .expect("the cancel request belongs to the request it cancels for");
    assert!(
        spans.iter().any(|span| {
            span.name == "router.dispatch"
                && span.trace_id == abort.trace_id
                && span.span_id == abort.parent_span_id
        }),
        "the cancel request is a child of the dispatch it cancels"
    );
    let outcome = string_attribute(dropped, "sgl_router.stream.outcome");
    assert!(
        outcome.is_some_and(|outcome| outcome != "ok"),
        "a dropped stream is not a stream that ended well: {outcome:?}"
    );
    assert_eq!(
        dropped.status.as_ref().map(|status| status.code),
        Some(StatusCode::Error as i32)
    );

    // Every request to an API the router converts is exported with the
    // conversions made for it, under its request span: the request's path,
    // and the formats each request span's conversions go from and to.
    let roots = |path: &str| -> Vec<&Span> {
        let mut roots: Vec<_> = http
            .iter()
            .copied()
            .filter(|span| string_attribute(span, "url.path") == Some(path))
            .collect();
        roots.sort_by_key(|span| span.start_time_unix_nano);
        roots
    };
    let conversions_under = |root: &Span| -> Vec<(Option<&str>, Option<&str>)> {
        spans
            .iter()
            .filter(|span| span.name == "router.convert" && span.parent_span_id == root.span_id)
            .map(|span| {
                (
                    string_attribute(span, "sgl_router.convert.from"),
                    string_attribute(span, "sgl_router.convert.to"),
                )
            })
            .collect()
    };
    // A request and its reply are both converted.
    for (path, api, requests) in [
        ("/v1/responses", "openai.responses", 2),
        ("/v1/messages", "anthropic.messages", 1),
    ] {
        let roots = roots(path);
        assert_eq!(roots.len(), requests, "{path}");
        for root in &roots {
            assert!(
                root.parent_span_id.is_empty(),
                "{path} starts its own trace"
            );
        }
        let buffered = conversions_under(roots[0]);
        assert_eq!(buffered.len(), 2, "the request and the reply: {buffered:?}");
        assert!(
            buffered.contains(&(Some(api), Some("chat.completions"))),
            "the request is converted: {buffered:?}"
        );
        assert!(
            buffered.contains(&(Some("chat.completions"), Some(api))),
            "the reply is converted: {buffered:?}"
        );
    }
    // A streamed reply is converted chunk by chunk, for as long as the stream.
    let streamed = conversions_under(roots("/v1/responses")[1]);
    assert_eq!(
        streamed.len(),
        2,
        "the request and the stream: {streamed:?}"
    );
    assert!(
        streamed.contains(&(Some("chat.completions"), Some("openai.responses"))),
        "a streamed reply is converted: {streamed:?}"
    );
    // A token count converts the request only, and reaches no worker.
    let counted = roots("/v1/messages/count_tokens")[0];
    assert_eq!(conversions_under(counted).len(), 1);
    assert!(
        !spans
            .iter()
            .any(|span| span.name == "router.dispatch" && span.trace_id == counted.trace_id),
        "a token count does not reach a worker"
    );
    // The native gRPC API exports the same stages under its request span.
    let grpc: Vec<_> = spans
        .iter()
        .filter(|span| span.name == "router.grpc")
        .collect();
    assert_eq!(grpc.len(), 1);
    assert_eq!(grpc[0].kind, SpanKind::Server as i32);
    assert_eq!(string_attribute(grpc[0], "rpc.system.name"), Some("grpc"));
    assert_eq!(
        string_attribute(grpc[0], "rpc.method"),
        Some("sglang.api.v1.SglangService/Generate")
    );
    assert_eq!(string_attribute(grpc[0], "rpc.status_code"), Some("OK"));
    assert_eq!(string_attribute(grpc[0], "rpc.system"), None);
    assert_eq!(string_attribute(grpc[0], "rpc.service"), None);
    assert_eq!(string_attribute(grpc[0], "rpc.grpc.status_code"), None);
    let grpc_prepare = spans
        .iter()
        .find(|span| span.name == "router.prepare" && span.parent_span_id == grpc[0].span_id)
        .expect("the gRPC request is prepared");
    assert_eq!(
        string_attribute(grpc_prepare, "sgl_router.endpoint"),
        Some("/sglang.api.v1.SglangService/Generate")
    );
    assert!(int_attribute(grpc_prepare, "sgl_router.request.input_tokens").is_some_and(|n| n > 0));
    // The preparation ends where the routing begins: it is not held open
    // over the dispatch and the response.
    let grpc_select = spans
        .iter()
        .find(|span| span.name == "router.select" && span.trace_id == grpc[0].trace_id)
        .expect("the gRPC request is routed");
    assert!(
        grpc_prepare.end_time_unix_nano <= grpc_select.start_time_unix_nano,
        "router.prepare ended at {} after router.select started at {}",
        grpc_prepare.end_time_unix_nano,
        grpc_select.start_time_unix_nano,
    );
    // The stages hang off the request as they do over HTTP.
    for stage in ["router.select", "router.dispatch"] {
        assert!(
            spans
                .iter()
                .any(|span| { span.name == stage && span.parent_span_id == grpc[0].span_id }),
            "{stage} is exported under the gRPC request"
        );
    }
    assert!(
        !spans.iter().any(|span| {
            span.name == "router.prefix_lookup" && span.trace_id == grpc[0].trace_id
        }),
        "no lookup, no lookup span: this router has no KV index nor radix tree"
    );
}
