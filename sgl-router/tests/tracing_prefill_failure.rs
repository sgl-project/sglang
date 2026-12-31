// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The span of a prefill leg that failed, in a binary of its own: the
//! OpenTelemetry pipeline is installed once a process.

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

/// A prefill leg the prefill worker refused records what it was refused with,
/// so the leg's span shows the failure on its own.
#[tokio::test]
async fn a_failed_prefill_leg_records_the_status_it_was_refused_with() {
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
    let (decode_url, _) = start_worker().await;
    prefill_worker.fail.store(1, SeqCst);
    let registry = Arc::new(WorkerRegistry::default());
    registry
        .add(worker("p", prefill_url.clone(), WorkerMode::Prefill))
        .unwrap();
    registry
        .add(worker("d", decode_url.clone(), WorkerMode::Decode))
        .unwrap();
    let mut cfg = config(decode_url.clone());
    cfg.proxy.max_attempts = NonZeroU32::new(1).unwrap();
    let (_, app) = router(cfg, registry);

    // Decode may answer before the prefill's failure ends the request, so the
    // client status says nothing about the leg.
    chat(app, &[], false).await;

    settle_open_spans().await;
    telemetry.shutdown().await;
    let spans = collector.spans();
    let prefill = spans
        .iter()
        .find(|span| span.name == "router.prefill")
        .expect("the prefill leg ran");
    assert_eq!(
        int_attribute(prefill, "http.response.status_code"),
        Some(500)
    );
    assert_eq!(
        prefill.status.as_ref().map(|status| status.code),
        Some(StatusCode::Error as i32),
        "the prefill leg failed"
    );
    assert_eq!(
        string_attribute(prefill, "error.type"),
        Some("500"),
        "the refusal is classified by the status that shows it"
    );
}
