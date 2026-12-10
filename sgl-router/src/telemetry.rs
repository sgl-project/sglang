// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The process-wide `tracing` pipeline: a log layer, and when
//! [`TraceConfig::enable_trace`] is set, an OpenTelemetry layer that exports
//! the router's spans to an OTLP gRPC endpoint.
//!
//! The OpenTelemetry layer is fed by ordinary `tracing` macros, so the code
//! that produces spans does not depend on whether they are exported.

use crate::config::{LogFormat, TraceConfig};
use anyhow::{Context, Result};
use opentelemetry::trace::TracerProvider;
use opentelemetry::KeyValue;
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_sdk::trace::{Sampler, SdkTracerProvider};
use opentelemetry_sdk::Resource;
use tracing_subscriber::filter::{filter_fn, LevelFilter};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::registry;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

/// Flushes exported spans when dropped at shutdown.
pub struct Telemetry {
    provider: Option<SdkTracerProvider>,
}

impl Telemetry {
    /// Install the global subscriber. A subscriber left by an embedding test
    /// harness is kept, as before.
    pub fn init(default_level: &str, format: LogFormat, trace: &TraceConfig) -> Result<Self> {
        let filter =
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
        let provider = if trace.enable_trace {
            Some(build_provider(trace)?)
        } else {
            None
        };
        let log = tracing_subscriber::fmt::layer().with_target(true);
        let install_result = match format {
            LogFormat::Json => install(log.json().with_filter(filter), provider.as_ref()),
            LogFormat::Text => install(log.with_filter(filter), provider.as_ref()),
        };
        crate::server::spans::set_exporting(provider.is_some());
        if let Err(e) = install_result {
            tracing::debug!(
                default_level = %default_level,
                ?format,
                error = %e,
                "tracing subscriber already installed; continuing"
            );
        }
        Ok(Self { provider })
    }

    /// Wait until queued spans have been handed to the collector. Runs off
    /// the runtime's worker threads: the exporter's connection is driven by
    /// tasks that need those threads to keep polling.
    pub async fn shutdown(&self) {
        let Some(provider) = self.provider.clone() else {
            return;
        };
        let result = tokio::task::spawn_blocking(move || provider.shutdown()).await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!(error = %e, "shutting down the span exporter"),
            Err(e) => tracing::warn!(error = %e, "the span exporter shutdown was cancelled"),
        }
    }
}

fn build_provider(trace: &TraceConfig) -> Result<SdkTracerProvider> {
    use opentelemetry_otlp::WithExportConfig;

    let mut exporter = opentelemetry_otlp::SpanExporter::builder().with_tonic();
    if let Some(endpoint) = &trace.otlp_traces_endpoint {
        exporter = exporter.with_endpoint(endpoint);
    }
    let exporter = exporter
        .build()
        .with_context(|| format!("build the OTLP span exporter for {trace:?}"))?;

    // `Resource::builder` adds the SDK and `OTEL_RESOURCE_ATTRIBUTES`
    // detectors; the name set here wins over `OTEL_SERVICE_NAME`, so the
    // variable is read first.
    let service_name = std::env::var("OTEL_SERVICE_NAME").unwrap_or_else(|_| "sgl-router".into());
    let resource = Resource::builder()
        .with_service_name(service_name)
        .with_attributes([
            KeyValue::new("service.version", crate::VERSION),
            KeyValue::new("process.pid", std::process::id().to_string()),
        ])
        .build();
    let mut builder = SdkTracerProvider::builder()
        .with_batch_exporter(exporter)
        .with_resource(resource);
    // Without a flag the SDK's default reads `OTEL_TRACES_SAMPLER` /
    // `OTEL_TRACES_SAMPLER_ARG`.
    if let Some(ratio) = trace.trace_sampler_ratio {
        builder = builder.with_sampler(Sampler::ParentBased(Box::new(Sampler::TraceIdRatioBased(
            ratio,
        ))));
    }
    let provider = builder.build();
    opentelemetry::global::set_tracer_provider(provider.clone());
    opentelemetry::global::set_text_map_propagator(TraceContextPropagator::new());
    Ok(provider)
}

/// The log layer under the OpenTelemetry layer, installed globally.
fn install(
    log: impl Layer<registry::Registry> + Send + Sync + 'static,
    provider: Option<&SdkTracerProvider>,
) -> Result<(), tracing_subscriber::util::TryInitError> {
    // The log layer keeps the `EnvFilter`; the OpenTelemetry layer exports the
    // router's own spans and INFO-and-above events only, so dependency spans
    // and DEBUG chatter never leave the pod.
    let otel = provider.map(|provider| {
        tracing_opentelemetry::layer()
            .with_tracer(provider.tracer("sgl-router"))
            .with_error_events_to_status(true)
            .with_filter(filter_fn(|meta| {
                meta.target().starts_with("sgl_router")
                    && (meta.is_span() || meta.level() <= &LevelFilter::INFO)
            }))
    });
    registry().with(log).with(otel).try_init()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::server::spans::TELEMETRY_TEST_LOCK.lock().unwrap()
    }

    #[test]
    fn init_is_idempotent() {
        let _lock = test_lock();
        Telemetry::init("info", LogFormat::Text, &TraceConfig::default()).unwrap();
        Telemetry::init("info", LogFormat::Json, &TraceConfig::default()).unwrap();
    }

    /// An exporter that cannot be built (an unreachable scheme) fails startup
    /// rather than silently dropping every span.
    #[test]
    fn an_unbuildable_exporter_is_an_error() {
        let _lock = test_lock();
        let trace = TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some("not a url".into()),
            trace_sampler_ratio: None,
        };
        let error = Telemetry::init("info", LogFormat::Text, &trace)
            .err()
            .expect("an invalid endpoint must be rejected");
        assert!(
            format!("{error:#}").contains("OTLP span exporter"),
            "{error:#}"
        );
    }
}
