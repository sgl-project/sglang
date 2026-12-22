// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The spans of a PD request, in a binary of its own: the OpenTelemetry
//! pipeline is installed once a process.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    chat, config, hex, int_attribute, router, settle_open_spans, start_grpc_collector,
    start_worker, string_attribute,
};
use opentelemetry_proto::tonic::trace::v1::span::SpanKind;
use opentelemetry_proto::tonic::trace::v1::Span;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::WorkerRegistry;
use std::sync::Arc;

fn worker(id: &str, url: String, mode: WorkerMode) -> WorkerSpec {
    WorkerSpec {
        id: WorkerId(id.into()),
        url,
        mode,
        model_ids: vec![ModelId("tiny".into())],
        bootstrap_port: Some(8998),
        ..Default::default()
    }
}

/// A PD request dispatches to the decode worker and runs a prefill leg under
/// that dispatch; both workers are called in the request's trace.
#[tokio::test]
async fn a_pd_request_exports_its_prefill_leg_under_the_dispatch() {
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

    let (prefill_url, prefill_worker) = start_worker().await;
    let (decode_url, decode_worker) = start_worker().await;
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add(worker("p", prefill_url.clone(), WorkerMode::Prefill))
        .unwrap();
    registry
        .add(worker("d", decode_url.clone(), WorkerMode::Decode))
        .unwrap();
    let (_, app) = router(config(decode_url.clone()), registry);

    for stream in [false, true] {
        let (status, body) = chat(app.clone(), &[], stream).await;
        assert_eq!(status, 200, "{body}");
    }

    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    let mut roots: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.http")
        .collect();
    roots.sort_by_key(|span| span.start_time_unix_nano);
    assert_eq!(
        roots.len(),
        2,
        "one request per response mode: {:?}",
        spans
            .iter()
            .map(|span| (
                &span.name,
                string_attribute(span, "url.path"),
                string_attribute(span, "sgl_router.stream.outcome"),
                span.start_time_unix_nano,
            ))
            .collect::<Vec<_>>()
    );
    for root in &roots {
        let dispatch = spans
            .iter()
            .find(|span| span.name == "router.dispatch" && span.parent_span_id == root.span_id)
            .expect("the request was dispatched");
        assert_eq!(dispatch.kind, SpanKind::Client as i32);
        assert_eq!(
            string_attribute(dispatch, "sgl_router.worker.url"),
            Some(decode_url.as_str())
        );
        assert_eq!(
            string_attribute(dispatch, "url.full"),
            Some(format!("{decode_url}/v1/chat/completions").as_str())
        );
        assert_eq!(
            string_attribute(dispatch, "sgl_router.prefill.worker.url"),
            Some(prefill_url.as_str())
        );
        let prefill = spans
            .iter()
            .find(|span| span.name == "router.prefill" && span.parent_span_id == dispatch.span_id)
            .expect("the prefill leg ran under the dispatch");
        assert_eq!(prefill.kind, SpanKind::Client as i32);
        assert_eq!(
            string_attribute(prefill, "sgl_router.worker.url"),
            Some(prefill_url.as_str())
        );
        assert_eq!(
            string_attribute(prefill, "http.request.method"),
            Some("POST")
        );
        assert_eq!(
            string_attribute(prefill, "url.full"),
            Some(format!("{prefill_url}/v1/chat/completions").as_str())
        );
        assert_eq!(
            string_attribute(prefill, "server.address"),
            Some("127.0.0.1")
        );
        assert_eq!(
            int_attribute(prefill, "http.response.status_code"),
            Some(200),
            "the prefill leg records what it was answered with"
        );
        let room = string_attribute(prefill, "sgl_router.pd.bootstrap_room")
            .and_then(|room| room.parse::<u64>().ok())
            .expect("the prefill leg carries the bootstrap room");
        assert_ne!(room, 0);
    }

    // The last request: both workers were called in its trace.
    let last = roots[1];
    for worker in [&prefill_worker, &decode_worker] {
        let traceparent = worker.traceparent.lock().unwrap().clone().unwrap();
        let fields: Vec<_> = traceparent.split('-').collect();
        assert_eq!(fields[1], hex(&last.trace_id), "{traceparent}");
        assert_eq!(fields[3], "01", "{traceparent}");
    }
}
