// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The spans of a `--pd-one-token-on-prefill-only` request, in a binary of its
//! own: the OpenTelemetry pipeline is installed once a process.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    config, post_json, router, settle_open_spans, start_grpc_collector, start_worker,
    string_attribute,
};
use opentelemetry_proto::tonic::trace::v1::Span;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::telemetry::Telemetry;
use sgl_router::workers::worker::EngineProfile;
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

/// A request the prefill answers alone names only the worker that answered:
/// the decode worker it never called is named on neither its select span nor
/// its dispatch span.
#[tokio::test]
async fn a_one_token_request_names_only_the_prefill() {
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

    let (prefill_url, _) = start_worker().await;
    let (decode_url, decode_worker) = start_worker().await;
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add_with_cb(
            worker("p", prefill_url.clone(), WorkerMode::Prefill),
            None,
            EngineProfile {
                prefill_answers_alone: true,
                ..sgl_router::workers::WireProtocol::default().into()
            },
        )
        .unwrap();
    registry
        .add(worker("d", decode_url.clone(), WorkerMode::Decode))
        .unwrap();
    let mut cfg = config(decode_url.clone());
    cfg.proxy.one_token_on_prefill_only = true;
    let (_, app) = router(cfg, registry);

    let chat = |max_tokens: u64| {
        serde_json::json!({
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": max_tokens,
        })
    };
    let (status, body) = post_json(app.clone(), "/v1/chat/completions", chat(1)).await;
    assert_eq!(status, 200, "{body}");
    assert!(
        decode_worker.traceparent.lock().unwrap().is_none(),
        "the one-token request never reached decode"
    );
    let (status, body) = post_json(app.clone(), "/v1/chat/completions", chat(2)).await;
    assert_eq!(status, 200, "{body}");

    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    let mut roots: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.http")
        .collect();
    roots.sort_by_key(|span| span.start_time_unix_nano);
    assert_eq!(roots.len(), 2, "one request per token budget");

    let dispatch_under = |root: &Span| {
        spans
            .iter()
            .find(|span| span.name == "router.dispatch" && span.parent_span_id == root.span_id)
            .unwrap_or_else(|| panic!("the request was dispatched"))
    };
    let select_under = |root: &Span| {
        spans
            .iter()
            .find(|span| span.name == "router.select" && span.parent_span_id == root.span_id)
            .unwrap_or_else(|| panic!("the request selected a worker"))
    };
    let alone = dispatch_under(roots[0]);
    assert_eq!(
        string_attribute(alone, "sgl_router.worker.url"),
        Some(prefill_url.as_str())
    );
    assert_eq!(
        string_attribute(alone, "sgl_router.prefill.worker.url"),
        None,
        "no decode leg, so no prefill leg to name"
    );
    assert!(
        !spans
            .iter()
            .any(|span| { span.name == "router.prefill" && span.trace_id == roots[0].trace_id }),
        "the one-token request ran no prefill leg"
    );

    let pd = dispatch_under(roots[1]);
    assert_eq!(
        string_attribute(pd, "sgl_router.worker.url"),
        Some(decode_url.as_str())
    );
    assert_eq!(
        string_attribute(pd, "sgl_router.prefill.worker.url"),
        Some(prefill_url.as_str())
    );

    // The stage that picked the workers names the ones the request was sent
    // to as well.
    let alone_select = select_under(roots[0]);
    assert_eq!(
        string_attribute(alone_select, "sgl_router.worker.url"),
        Some(prefill_url.as_str()),
        "the one-token request is answered by the prefill alone"
    );
    assert_eq!(
        string_attribute(alone_select, "sgl_router.prefill.worker.url"),
        None,
        "no decode leg, so no prefill leg to name"
    );
    let pd_select = select_under(roots[1]);
    assert_eq!(
        string_attribute(pd_select, "sgl_router.worker.url"),
        Some(decode_url.as_str())
    );
    assert_eq!(
        string_attribute(pd_select, "sgl_router.prefill.worker.url"),
        Some(prefill_url.as_str())
    );
}
