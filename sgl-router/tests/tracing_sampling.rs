// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Sampling, in a binary of its own: the OpenTelemetry pipeline, and with it
//! the sampler, is installed once a process.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    chat, config, hex, router, settle_open_spans, start_grpc_collector, start_worker,
};
use opentelemetry_proto::tonic::trace::v1::Span;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::WorkerRegistry;
use std::sync::Arc;

const CALLER_TRACE_ID: &str = "0af7651916cd43dd8448eb211c80319c";
const CALLER_SPAN_ID: &str = "b7ad6b7169203331";

/// The ratio decides for a request without a trace context; a sampled caller
/// decides for the router, an unsampled one as well. Level 1 exports the
/// request span and the call that reached the worker, nothing else.
#[tokio::test]
async fn the_ratio_and_a_sampled_caller_decide_what_is_exported() {
    let (collector_url, collector) = start_grpc_collector().await;
    let telemetry = Telemetry::init(
        "warn",
        sgl_router::config::LogFormat::Text,
        &TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some(collector_url),
            // Nothing the router decides on its own is traced.
            trace_sampler_ratio: Some(0.0),
            trace_level: Some(TraceLevel::WorkerCalls),
            otlp_traces_protocol: Some(OtlpProtocol::Grpc),
        },
    )
    .unwrap();

    let (worker_url, worker) = start_worker().await;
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
    let (_, app) = router(config("http://127.0.0.1:1".into()), registry);

    for _ in 0..4 {
        let (status, body) = chat(app.clone(), &[], false).await;
        assert_eq!(status, 200, "{body}");
    }
    let (status, body) = chat(
        app.clone(),
        &[(
            "traceparent",
            format!("00-{CALLER_TRACE_ID}-{CALLER_SPAN_ID}-00"),
        )],
        false,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = chat(
        app.clone(),
        &[(
            "traceparent",
            format!("00-{CALLER_TRACE_ID}-{CALLER_SPAN_ID}-01"),
        )],
        false,
    )
    .await;
    assert_eq!(status, 200, "{body}");

    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    assert!(
        spans
            .iter()
            .all(|span| hex(&span.trace_id) == CALLER_TRACE_ID),
        "a span left the sampled caller's trace: {:?}",
        spans.iter().map(|span| &span.name).collect::<Vec<_>>()
    );
    let roots: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.http")
        .collect();
    assert_eq!(
        roots.len(),
        1,
        "one request was sampled, by its caller: {:?}",
        spans.iter().map(|span| &span.name).collect::<Vec<_>>()
    );
    assert_eq!(hex(&roots[0].parent_span_id), CALLER_SPAN_ID);
    // Level 1: the request and the call that reached the worker.
    for span in &spans {
        assert!(
            matches!(span.name.as_str(), "router.http" | "router.dispatch"),
            "{} is above level 1",
            span.name
        );
    }
    let dispatches: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.dispatch")
        .collect();
    assert_eq!(dispatches.len(), 1);
    assert_eq!(dispatches[0].parent_span_id, roots[0].span_id);

    // The worker is sent under the request's span, in the caller's trace.
    let traceparent = worker.traceparent.lock().unwrap().clone().unwrap();
    let fields: Vec<_> = traceparent.split('-').collect();
    assert_eq!(fields[1], CALLER_TRACE_ID, "{traceparent}");
    assert_eq!(fields[3], "01", "{traceparent}");
}
