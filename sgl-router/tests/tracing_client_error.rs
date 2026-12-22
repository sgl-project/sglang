// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The spans of a request a worker refuses with a 4xx, in a binary of its own:
//! the OpenTelemetry pipeline is installed once a process.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    chat, config, int_attribute, router, settle_open_spans, start_grpc_collector, start_worker,
    string_attribute,
};
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::WorkerRegistry;
use std::num::NonZeroU32;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::Arc;

/// A 4xx the router passes through is the caller's error on the request span,
/// and an error of the router's call to the worker on the dispatch span.
#[tokio::test]
async fn a_refused_request_is_an_error_of_the_dispatch_alone() {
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

    let (worker_url, worker) = start_worker().await;
    worker.reject.store(1, SeqCst);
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
    let mut cfg = config(worker_url.clone());
    cfg.proxy.max_attempts = NonZeroU32::new(1).unwrap();
    let (_, app) = router(cfg, registry);

    let (status, body) = chat(app, &[], false).await;
    assert_eq!(status, 400, "{body}");

    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    let root = spans
        .iter()
        .find(|span| span.name == "router.http")
        .expect("the request is exported");
    let dispatch = spans
        .iter()
        .find(|span| span.name == "router.dispatch" && span.parent_span_id == root.span_id)
        .expect("the request was dispatched");
    assert_eq!(
        int_attribute(dispatch, "http.response.status_code"),
        Some(400)
    );
    assert_eq!(
        dispatch.status.as_ref().map(|status| status.code),
        Some(StatusCode::Error as i32),
        "the router's call to the worker was refused"
    );
    assert_eq!(
        string_attribute(dispatch, "error.type"),
        Some("400"),
        "the refusal is classified by the status that shows it"
    );
    assert_eq!(int_attribute(root, "http.response.status_code"), Some(400));
    assert_ne!(
        root.status.as_ref().map(|status| status.code),
        Some(StatusCode::Error as i32),
        "the router answered its caller as the worker did"
    );
    assert_eq!(
        string_attribute(root, "error.type"),
        None,
        "the caller's own error is no class of error of the router's"
    );
}
