// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The span of a dispatch the worker never answered, in a binary of its own:
//! the OpenTelemetry pipeline is installed once a process.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    chat, config, int_attribute, router, settle_open_spans, start_grpc_collector, string_attribute,
};
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::WorkerRegistry;
use std::num::NonZeroU32;
use std::sync::Arc;

/// A worker that cannot be reached answers nothing, so its dispatch records
/// no status code and is an error all the same.
#[tokio::test]
async fn a_dispatch_that_was_never_answered_records_no_status_code() {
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

    // A port nothing listens on, released before the request is made.
    let unreachable = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", listener.local_addr().unwrap())
    };
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add(WorkerSpec {
            id: WorkerId("w1".into()),
            url: unreachable.clone(),
            mode: WorkerMode::Plain,
            model_ids: vec![ModelId("tiny".into())],
            ..Default::default()
        })
        .unwrap();
    let mut cfg = config(unreachable.clone());
    cfg.proxy.max_attempts = NonZeroU32::new(1).unwrap();
    let (_, app) = router(cfg, registry);

    let (status, body) = chat(app, &[], false).await;
    assert!(status >= 500, "{body}");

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
        None,
        "the worker answered no status"
    );
    assert_eq!(
        dispatch.status.as_ref().map(|status| status.code),
        Some(StatusCode::Error as i32),
        "the call to the worker failed"
    );
    assert_eq!(
        string_attribute(dispatch, "error.type"),
        Some("no_response"),
        "no status code shows what went wrong, so its class is named"
    );
    assert_eq!(
        int_attribute(root, "http.response.status_code"),
        Some(i64::from(status)),
        "the router did answer its caller"
    );
    assert_eq!(
        string_attribute(root, "error.type"),
        Some(status.to_string().as_str()),
        "the request failed with the status the router answered with"
    );

    // The request that cancels the engine request could not be sent either.
    let abort = spans
        .iter()
        .find(|span| span.name == "router.abort" && span.parent_span_id == dispatch.span_id)
        .expect("the cancel request is exported");
    assert_eq!(
        string_attribute(abort, "error.type"),
        Some("engine_abort_failed")
    );
}
