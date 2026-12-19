// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The `router.decode_admit` span of `--decode-dispatch-limit`, in a binary of
//! its own: the OpenTelemetry pipeline is installed once a process.

#[path = "tracing_support/mod.rs"]
mod support;

use crate::support::{
    config, int_attribute, post_json, settle_open_spans, start_grpc_collector, start_worker,
    string_attribute,
};
use opentelemetry_proto::tonic::trace::v1::span::SpanKind;
use opentelemetry_proto::tonic::trace::v1::status::StatusCode;
use opentelemetry_proto::tonic::trace::v1::Span;
use sgl_router::config::{OtlpProtocol, TraceConfig, TraceLevel};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::AppContext;
use sgl_router::state::load_monitor::router_inflight_load::{
    RouterInflightLoadRegistry, SystemTimeClock,
};
use sgl_router::telemetry::Telemetry;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::WorkerRegistry;
use std::num::NonZeroU32;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::Arc;
use std::time::Duration;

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

/// A request waiting for the decode gate reports under its dispatch how the
/// wait ended: admitted, abandoned because its prefill leg failed, or ended
/// by the request's expiration.
#[tokio::test]
async fn decode_admission_reports_how_the_wait_ended() {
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
    let (decode_url, _decode_worker) = start_worker().await;
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add(worker("p", prefill_url, WorkerMode::Prefill))
        .unwrap();
    registry
        .add(worker("d", decode_url.clone(), WorkerMode::Decode))
        .unwrap();
    let mut cfg = config(decode_url.clone());
    // One decode per prefill, and a request waiting for it expires after three seconds.
    cfg.proxy.decode_dispatch_limit = Some(NonZeroU32::new(1).unwrap());
    cfg.router_inflight_load.stale_request_timeout_secs = 3;
    let inflight = RouterInflightLoadRegistry::new(
        Arc::new(SystemTimeClock),
        Duration::from_secs(cfg.router_inflight_load.stale_request_timeout_secs),
    );
    let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap());
    let policies = Arc::new(build_registry_with_defaults(&cfg).unwrap());
    // The hanging prefill leg ends when the test ends it, well before this.
    let proxy = Arc::new(Proxy::new(Duration::from_secs(30)).unwrap());
    let ctx = Arc::new(AppContext::with_router_inflight_load(
        cfg, tokenizers, proxy, registry, policies, inflight,
    ));
    let app = build_router(ctx);

    let chat = || {
        let app = app.clone();
        async move {
            post_json(
                app,
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "tiny", "messages": [{"role": "user", "content": "hi"}]
                }),
            )
            .await
        }
    };
    // Sent one after another, each request's prefill leg is the next to
    // reach the prefill worker: a counter set before a request is consumed by
    // that request's prefill leg.
    // Admitted at once: the gate is free. Its answer returns with the decode
    // while its prefill leg hangs and keeps the gate closed.
    prefill_worker.hang.store(1, SeqCst);
    let holder = chat().await;
    // Waits for the gate until its own prefill leg fails.
    prefill_worker.fail.store(1, SeqCst);
    let prefill_failed = chat().await;
    // Waits for the gate until the request expires.
    let expired = chat().await;
    let replies = [holder, prefill_failed, expired];

    // Ends the hanging prefill leg, which holds its request's spans open.
    prefill_worker.unhang.notify_one();
    settle_open_spans().await;
    telemetry.shutdown().await;
    // The request that expired and the one whose prefill failed answer their
    // errors; the holder gets the decode's answer.
    for ((status, _), expected) in replies.iter().zip([200, 502, 504]) {
        assert_eq!(*status, expected, "{replies:?}");
    }

    let spans = collector.spans();
    let mut roots: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.http")
        .collect();
    roots.sort_by_key(|span| span.start_time_unix_nano);
    let mut admissions: Vec<&Span> = spans
        .iter()
        .filter(|span| span.name == "router.decode_admit")
        .collect();
    admissions.sort_by_key(|span| span.start_time_unix_nano);
    assert_eq!(roots.len(), 3, "one request each: {replies:?}");
    assert_eq!(
        admissions.len(),
        3,
        "one admission per request: {:?}",
        spans.iter().map(|span| &span.name).collect::<Vec<_>>()
    );
    let outcomes = ["admitted", "prefill_failed", "expired"];
    for ((root, admission), outcome) in roots.iter().zip(&admissions).zip(outcomes) {
        assert_eq!(admission.trace_id, root.trace_id, "{outcome}");
        assert_eq!(admission.kind, SpanKind::Internal as i32);
        let dispatch = spans
            .iter()
            .find(|span| span.name == "router.dispatch" && span.parent_span_id == root.span_id)
            .expect("the request was dispatched");
        assert_eq!(admission.parent_span_id, dispatch.span_id, "{outcome}");
        assert_eq!(
            string_attribute(admission, "sgl_router.worker.url"),
            Some(decode_url.as_str()),
            "{outcome}"
        );
        assert_eq!(
            string_attribute(admission, "sgl_router.decode_admit.outcome"),
            Some(outcome)
        );
        let status_code = int_attribute(admission, "http.response.status_code");
        let is_error =
            admission.status.as_ref().map(|status| status.code) == Some(StatusCode::Error as i32);
        if outcome == "expired" {
            assert_eq!(status_code, Some(504));
            assert!(is_error, "an expired wait is an error");
            assert_eq!(
                int_attribute(root, "http.response.status_code"),
                Some(504),
                "the request ends as a gateway timeout"
            );
        } else {
            assert_eq!(status_code, None, "{outcome}");
            assert!(!is_error, "{outcome}");
        }
    }
}
