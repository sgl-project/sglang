// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The spans of a request that arrived over gRPC, in a binary of its own: the
//! OpenTelemetry pipeline is installed once a process.

#[path = "proxy/common/grpc_engine.rs"]
mod grpc_engine;
#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    config, int_attribute, router, settle_open_spans, start_grpc_collector, string_attribute,
};
use futures::stream::{self, StreamExt};
use grpc_engine::MockEngine;
use opentelemetry_proto::tonic::trace::v1::span::SpanKind;
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::{EngineProfile, WorkerRegistry};
use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;
use sglang_api_types::api::v1::{self as proto, generate_stream_item};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;
use tokio::net::TcpListener;

const RPC: &str = "sglang.api.v1.SglangService/Generate";

/// The router's call to an engine over gRPC is an RPC client span: it names the
/// RPC and where it goes, and records the gRPC status the call ended with
/// rather than an HTTP status. A call the engine failed is an error of the
/// dispatch and of the request alike.
#[tokio::test]
async fn a_call_to_an_engine_over_grpc_records_the_status_of_the_rpc() {
    let (collector_url, collector) = start_grpc_collector().await;
    let telemetry = Telemetry::init(
        "warn",
        sgl_router::config::LogFormat::Text,
        &TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some(collector_url),
            trace_sampler_ratio: Some(1.0),
            trace_level: Some(TraceLevel::All),
            otlp_traces_protocol: Some(OtlpProtocol::Grpc),
        },
    )
    .unwrap();

    // The first call fails inside the RPC; the second is answered.
    let calls = Arc::new(AtomicUsize::new(0));
    let engine_calls = Arc::clone(&calls);
    let grpc_port = MockEngine::default()
        .stream(
            "Generate",
            move |_request: tonic::Request<proto::GenerateRequest>| {
                let item: Result<proto::GenerateStreamItem, tonic::Status> = if engine_calls
                    .fetch_add(1, SeqCst)
                    == 0
                {
                    Err(tonic::Status::unavailable("the engine is down"))
                } else {
                    Ok(proto::GenerateStreamItem {
                        item: Some(generate_stream_item::Item::Frame(proto::GenerateResponse {
                            text: "ok".into(),
                            meta_info: Some(proto::GenerateMetaInfo {
                                finish_reason: Some(proto::FinishReason::stop(None)),
                                ..Default::default()
                            }),
                            ..Default::default()
                        })),
                    })
                };
                stream::iter([item]).boxed()
            },
        )
        .start()
        .await;
    let worker_url = format!("http://127.0.0.1:{grpc_port}");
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
    let mut cfg = config(worker_url);
    cfg.proxy.max_attempts = NonZeroU32::new(1).unwrap();
    let (ctx, _app) = router(cfg, registry);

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
    assert!(
        grpc.generate(generate.clone()).await.is_err(),
        "the engine failed the first call"
    );
    grpc.generate(generate).await.expect("the second call");

    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    let mut roots: Vec<_> = spans
        .iter()
        .filter(|span| span.name == "router.grpc")
        .collect();
    roots.sort_by_key(|span| span.start_time_unix_nano);
    assert_eq!(roots.len(), 2, "one request span per call");

    // An OTLP span always carries a status; an unset one is not an error.
    let is_error = |span: &opentelemetry_proto::tonic::trace::v1::Span| {
        span.status.as_ref().map(|status| status.code) == Some(StatusCode::Error as i32)
    };
    for (root, (code, error)) in roots.iter().zip([("UNAVAILABLE", true), ("OK", false)]) {
        assert_eq!(root.kind, SpanKind::Server as i32);
        assert_eq!(string_attribute(root, "rpc.system.name"), Some("grpc"));
        assert_eq!(string_attribute(root, "rpc.method"), Some(RPC));
        assert_eq!(string_attribute(root, "rpc.status_code"), Some(code));
        assert_eq!(string_attribute(root, "rpc.grpc.status_code"), None);
        assert_eq!(string_attribute(root, "rpc.service"), None);
        assert_eq!(string_attribute(root, "rpc.system"), None);
        assert_eq!(is_error(root), error, "the request span of a {code} answer");

        let dispatch = spans
            .iter()
            .find(|span| span.name == "router.dispatch" && span.parent_span_id == root.span_id)
            .expect("the request was dispatched");
        assert_eq!(dispatch.kind, SpanKind::Client as i32);
        assert_eq!(string_attribute(dispatch, "rpc.system.name"), Some("grpc"));
        assert_eq!(string_attribute(dispatch, "rpc.method"), Some(RPC));
        assert_eq!(
            string_attribute(dispatch, "server.address"),
            Some("127.0.0.1")
        );
        assert_eq!(
            int_attribute(dispatch, "server.port"),
            Some(i64::from(grpc_port))
        );
        assert_eq!(string_attribute(dispatch, "rpc.status_code"), Some(code));
        assert_eq!(
            int_attribute(dispatch, "http.response.status_code"),
            None,
            "a gRPC call is answered with a gRPC status, not an HTTP one"
        );
        assert_eq!(is_error(dispatch), error, "the dispatch of a {code} answer");
        assert_eq!(
            string_attribute(dispatch, "error.type"),
            error.then_some(code)
        );
    }
}
