// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Spans exported over OTLP/HTTP, down to a trace level below the default: a
//! binary of its own, as the OpenTelemetry pipeline is installed once a
//! process.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    chat, config, post_json, router, settle_open_spans, start_http_collector, start_worker,
    string_attribute,
};
use axum::http::Request;
use opentelemetry_proto::tonic::trace::v1::span::SpanKind;
use opentelemetry_proto::tonic::trace::v1::Span;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::WorkerRegistry;
use std::sync::Arc;
use tower::ServiceExt;

#[tokio::test]
async fn spans_reach_an_http_collector_as_protobuf_down_to_a_level() {
    let (collector_url, collector) = start_http_collector().await;
    let telemetry = Telemetry::init(
        "warn",
        sgl_router::config::LogFormat::Text,
        &TraceConfig {
            enable_trace: true,
            // The endpoint is used as it is: the signal's path is part of it.
            otlp_traces_endpoint: Some(format!("{collector_url}/v1/traces")),
            trace_sampler_ratio: Some(1.0),
            trace_level: Some(TraceLevel::Stages),
            otlp_traces_protocol: Some(OtlpProtocol::HttpProtobuf),
        },
    )
    .unwrap();

    let (worker_url, _) = start_worker().await;
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add(WorkerSpec {
            id: WorkerId("w1".into()),
            url: worker_url.clone(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        })
        .unwrap();
    let (_, app) = router(config(worker_url.clone()), registry);

    let (status, body) = chat(app.clone(), &[], true).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = chat(app.clone(), &[], false).await;
    assert_eq!(status, 200, "{body}");
    // Converted to a chat completion and back, without a conversion span.
    let (status, body) = post_json(
        app.clone(),
        "/v1/responses",
        serde_json::json!({"model": "tiny", "input": "reply OK"}),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    // Not a traced route.
    let response = app
        .clone()
        .oneshot(
            Request::get("/healthz")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);

    settle_open_spans().await;
    telemetry.shutdown().await;
    let content_types = collector.content_types();
    assert!(
        !content_types.is_empty()
            && content_types
                .iter()
                .all(|ct| ct == "application/x-protobuf"),
        "every export is protobuf: {content_types:?}"
    );
    let spans = collector.spans();
    let roots: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.http")
        .collect();
    assert_eq!(
        roots.len(),
        3,
        "{:?}",
        roots
            .iter()
            .map(|span| string_attribute(span, "url.path"))
            .collect::<Vec<_>>()
    );

    for root in &roots {
        for stage in ["router.prepare", "router.select", "router.dispatch"] {
            let exported = spans
                .iter()
                .filter(|span| span.name == stage && span.parent_span_id == root.span_id)
                .count();
            assert_eq!(exported, 1, "{stage}: one per request");
        }
        let dispatch = spans
            .iter()
            .find(|span| span.name == "router.dispatch" && span.parent_span_id == root.span_id)
            .unwrap();
        assert_eq!(dispatch.kind, SpanKind::Client as i32);
        assert_eq!(
            string_attribute(dispatch, "sgl_router.worker.url"),
            Some(worker_url.as_str())
        );
        // Every span of the request is under the request's span.
        assert!(
            spans
                .iter()
                .filter(|span| span.trace_id == root.trace_id)
                .all(|span| span.span_id == root.span_id || span.parent_span_id == root.span_id),
            "level 2 exports the stages directly under the request"
        );
    }
    // A level below the default leaves out the conversions.
    assert!(
        !spans.iter().any(|span| span.name == "router.convert"),
        "the conversions are exported from level 3"
    );
    assert!(
        spans
            .iter()
            .all(|span| roots.iter().any(|root| root.trace_id == span.trace_id)),
        "no span leaves a request's trace"
    );
}
