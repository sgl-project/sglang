// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! The process-wide `tracing` pipeline: a log layer, and when
//! [`TraceConfig::enable_trace`] is set, an OpenTelemetry layer that exports
//! the router's spans to an OTLP endpoint over gRPC or HTTP.
//!
//! The OpenTelemetry layer is fed by ordinary `tracing` macros, so the code
//! that produces spans does not depend on whether they are exported.

use crate::config::{LogFormat, OtlpProtocol, TraceConfig, TraceLevel};
use crate::server::spans::attr;
use anyhow::{anyhow, Context, Result};
use bytes::Bytes;
use opentelemetry::propagation::TextMapCompositePropagator;
use opentelemetry::trace::TracerProvider;
use opentelemetry::KeyValue;
use opentelemetry_http::{HttpClient, HttpError, Request, Response};
use opentelemetry_sdk::propagation::{BaggagePropagator, TraceContextPropagator};
use opentelemetry_sdk::trace::{Sampler, SdkTracerProvider};
use opentelemetry_sdk::Resource;
use std::time::Duration;
use tracing_subscriber::filter::filter_fn;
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
        let level = if trace.enable_trace {
            trace.trace_level.unwrap_or_default()
        } else {
            TraceLevel::Off
        };
        // At level 0 no span can exist, so no exporter, batch thread or
        // provider is built either; a bad ratio is still refused.
        let provider = if trace.enable_trace {
            crate::config::validate_trace_sampler_ratio(trace.trace_sampler_ratio)?;
            (level != TraceLevel::Off)
                .then(|| build_provider(trace))
                .transpose()?
        } else {
            None
        };
        let log = tracing_subscriber::fmt::layer().with_target(true);
        let install_result = match format {
            LogFormat::Json => install(log.json().with_filter(filter), provider.as_ref()),
            LogFormat::Text => install(log.with_filter(filter), provider.as_ref()),
        };
        crate::server::spans::set_level(level);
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
    let protocol = match trace.otlp_traces_protocol {
        Some(protocol) => protocol,
        None => protocol_from_env()?,
    };
    let exporter = match protocol {
        OtlpProtocol::Grpc => build_grpc_exporter(trace.otlp_traces_endpoint.as_deref()),
        OtlpProtocol::HttpProtobuf => build_http_exporter(trace.otlp_traces_endpoint.as_deref()),
    }
    .with_context(|| format!("build the OTLP span exporter for {trace:?}"))?;

    // `Resource::builder` adds the SDK and `OTEL_RESOURCE_ATTRIBUTES`
    // detectors; the name set here wins over `OTEL_SERVICE_NAME`, so the
    // variable is read first.
    let service_name = std::env::var("OTEL_SERVICE_NAME").unwrap_or_else(|_| "sgl-router".into());
    let resource = Resource::builder()
        .with_service_name(service_name)
        .with_attributes([
            KeyValue::new(attr::SERVICE_VERSION, crate::VERSION),
            KeyValue::new(attr::PROCESS_PID, std::process::id().to_string()),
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
    opentelemetry::global::set_text_map_propagator(propagator());
    Ok(provider)
}

/// `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`, then `OTEL_EXPORTER_OTLP_PROTOCOL`;
/// gRPC when neither is set.
fn protocol_from_env() -> Result<OtlpProtocol> {
    const VARIABLES: [&str; 2] = [
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
    ];
    for variable in VARIABLES {
        if let Ok(value) = std::env::var(variable) {
            return OtlpProtocol::parse(&value).ok_or_else(|| {
                anyhow!("invalid {variable} '{value}': expected grpc or http/protobuf")
            });
        }
    }
    Ok(OtlpProtocol::default())
}

fn build_grpc_exporter(endpoint: Option<&str>) -> Result<opentelemetry_otlp::SpanExporter> {
    use opentelemetry_otlp::WithExportConfig;

    let mut exporter = opentelemetry_otlp::SpanExporter::builder().with_tonic();
    if let Some(endpoint) = endpoint {
        exporter = exporter.with_endpoint(endpoint);
    }
    Ok(exporter.build()?)
}

/// The exporter reads `OTEL_EXPORTER_OTLP_TRACES_HEADERS`, the timeout and the
/// compression setting itself; the client only sends what it is handed.
fn build_http_exporter(endpoint: Option<&str>) -> Result<opentelemetry_otlp::SpanExporter> {
    use opentelemetry_otlp::{WithExportConfig, WithHttpConfig};

    let mut exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_http_client(ExportHttpClient {
            client: reqwest::Client::builder()
                .timeout(export_timeout())
                .build()?,
            timeout: export_timeout(),
        });
    if let Some(endpoint) = endpoint {
        exporter = exporter.with_endpoint(endpoint);
    }
    Ok(exporter.build()?)
}

/// `OTEL_EXPORTER_OTLP_TRACES_TIMEOUT`, then `OTEL_EXPORTER_OTLP_TIMEOUT`, in
/// milliseconds; ten seconds, as for the SDK's own clients.
fn export_timeout() -> Duration {
    const VARIABLES: [&str; 2] = [
        "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT",
        "OTEL_EXPORTER_OTLP_TIMEOUT",
    ];
    VARIABLES
        .iter()
        .find_map(|variable| std::env::var(variable).ok()?.parse::<u64>().ok())
        .map_or(Duration::from_secs(10), Duration::from_millis)
}

/// Sends OTLP/HTTP exports with the router's reqwest client, so the export
/// connection shares its TLS stack and proxy settings.
#[derive(Debug)]
struct ExportHttpClient {
    client: reqwest::Client,
    timeout: Duration,
}

/// Drives the export connections, on the first export: the SDK's batch
/// processor polls the client on a thread of its own, outside the router's
/// runtime, where reqwest cannot connect. Started there and never dropped:
/// a runtime dropped inside another runtime's context panics.
static EXPORT_RUNTIME: std::sync::OnceLock<Result<tokio::runtime::Runtime, std::io::Error>> =
    std::sync::OnceLock::new();

fn export_runtime() -> Result<&'static tokio::runtime::Runtime, HttpError> {
    EXPORT_RUNTIME
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .thread_name("otlp-http-export")
                .worker_threads(1)
                .enable_all()
                .build()
        })
        .as_ref()
        .map_err(|error| error.to_string().into())
}

#[async_trait::async_trait]
impl HttpClient for ExportHttpClient {
    async fn send_bytes(&self, request: Request<Bytes>) -> Result<Response<Bytes>, HttpError> {
        export_runtime()?.block_on(async {
            let (parts, body) = request.into_parts();
            let mut outbound = self
                .client
                .request(
                    reqwest::Method::from_bytes(parts.method.as_str().as_bytes())?,
                    parts.uri.to_string(),
                )
                .timeout(self.timeout);
            for (name, value) in &parts.headers {
                outbound = outbound.header(name.as_str(), value.as_bytes());
            }
            let response = outbound.body(body).send().await?;
            // The status decides a retry, and `Retry-After` its delay.
            let mut reply = Response::builder().status(response.status().as_u16());
            for (name, value) in response.headers() {
                reply = reply.header(name, value);
            }
            Ok(reply.body(response.bytes().await?)?)
        })
    }
}

/// The W3C headers read from a caller and written to a worker: the trace
/// context, and the `baggage` the caller attached to the trace.
fn propagator() -> TextMapCompositePropagator {
    TextMapCompositePropagator::new(vec![
        Box::new(TraceContextPropagator::new()),
        Box::new(BaggagePropagator::new()),
    ])
}

/// The log layer under the OpenTelemetry layer, installed globally.
fn install(
    log: impl Layer<registry::Registry> + Send + Sync + 'static,
    provider: Option<&SdkTracerProvider>,
) -> Result<(), tracing_subscriber::util::TryInitError> {
    // The log layer keeps the `EnvFilter` it was built with.
    let otel = provider.map(otel_layer);
    registry().with(log).with(otel).try_init()
}

/// The OpenTelemetry layer: the router's own spans and its INFO and WARN
/// events, so dependency spans and DEBUG chatter never leave the pod. ERROR
/// events stay in the log layer, because this layer marks the span that holds
/// one as an error and the setters of `spans` own the status of a span. An
/// `error` field never marks a span either: the flag below turns that off.
pub(crate) fn otel_layer<S>(provider: &SdkTracerProvider) -> impl Layer<S> + Send + Sync + 'static
where
    S: tracing::Subscriber + for<'a> registry::LookupSpan<'a> + Send + Sync,
{
    tracing_opentelemetry::layer()
        .with_tracer(provider.tracer("sgl-router"))
        .with_error_events_to_status(false)
        .with_filter(filter_fn(|meta| {
            meta.target().starts_with("sgl_router")
                && (meta.is_span()
                    || matches!(*meta.level(), tracing::Level::INFO | tracing::Level::WARN))
        }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::spans::tests::{otel_subscriber, RecordingExporter};
    use opentelemetry::trace::Status;

    fn test_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::server::spans::TELEMETRY_TEST_LOCK.lock().unwrap()
    }

    /// Every shape an event can take: each level, with and without a message,
    /// with and without an `error` field.
    fn record_every_event_shape() {
        tracing::info!("a message");
        tracing::info!(error = %"boom", "a message");
        tracing::event!(name: "named", tracing::Level::INFO, error = %"boom");
        tracing::warn!("a message");
        tracing::warn!(error = %"boom", "a message");
        tracing::event!(name: "named", tracing::Level::WARN, error = %"boom");
        tracing::error!("a message");
        tracing::error!(error = %"boom", "a message");
        tracing::event!(name: "named", tracing::Level::ERROR, error = %"boom");
    }

    /// The level an exported event was recorded at.
    fn event_level(event: &opentelemetry::trace::Event) -> &str {
        event
            .attributes
            .iter()
            .find(|attribute| attribute.key.as_str() == "level")
            .and_then(|attribute| match &attribute.value {
                opentelemetry::Value::String(level) => Some(level.as_str()),
                _ => None,
            })
            .unwrap_or("")
    }

    /// No event marks a span as an error, whatever its level, message or
    /// fields: the setters of `spans` own the status. An ERROR event is not
    /// exported at all, because the layer marks the span that holds one.
    #[test]
    fn no_event_marks_a_span_as_an_error() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        {
            let span = tracing::info_span!("router.dispatch");
            let _entered = span.enter();
            record_every_event_shape();
        }
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(spans.len(), 1, "one span per test");
        let levels: Vec<&str> = spans[0].events.iter().map(event_level).collect();
        assert_eq!(
            levels,
            ["INFO", "INFO", "INFO", "WARN", "WARN", "WARN"],
            "the INFO and WARN events are exported, the ERROR ones are not"
        );
        assert!(
            matches!(spans[0].status, Status::Unset),
            "the span is not an error: {:?}",
            spans[0].status
        );
    }

    /// An event does not describe a span the router marked: the description
    /// stays empty, so `error.type` alone says what went wrong. The ERROR
    /// events of this test never reach the layer, so what it guards is the
    /// `error` field of an event.
    #[test]
    fn no_event_changes_a_span_the_router_marked() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        {
            let span = tracing::info_span!("router.dispatch");
            crate::server::spans::set_client_error(&span, "no_response");
            let _entered = span.enter();
            record_every_event_shape();
        }
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(spans.len(), 1, "one span per test");
        match &spans[0].status {
            Status::Error { description } => assert!(
                description.is_empty(),
                "the description is empty: {description:?}"
            ),
            status => panic!("the span is not an error: {status:?}"),
        }
    }

    /// The levels of the events a layer beside the OpenTelemetry one records.
    #[derive(Clone, Default)]
    struct RecordedLevels(std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>);

    impl<S: tracing::Subscriber> Layer<S> for RecordedLevels {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            self.0
                .lock()
                .unwrap()
                .push(event.metadata().level().as_str());
        }
    }

    /// An ERROR event stays out of the exported span without leaving the
    /// process: a second layer, such as the log layer, still records it.
    #[test]
    fn an_error_event_reaches_another_layer_but_is_not_exported() {
        let _lock = test_lock();
        let exporter = RecordingExporter::default();
        let provider = SdkTracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let recorded = RecordedLevels::default();
        let subscriber = registry()
            .with(recorded.clone())
            .with(otel_layer(&provider));
        let _guard = tracing::subscriber::set_default(subscriber);
        {
            let span = tracing::info_span!("router.http");
            let _entered = span.enter();
            tracing::error!("internal error serving request");
        }
        provider.force_flush().unwrap();
        assert_eq!(
            *recorded.0.lock().unwrap(),
            ["ERROR"],
            "the second layer records the ERROR event"
        );
        let spans = exporter.spans();
        assert_eq!(spans.len(), 1, "one span per test");
        assert_eq!(
            spans[0].events.iter().count(),
            0,
            "the ERROR event is not exported"
        );
        assert!(
            matches!(spans[0].status, Status::Unset),
            "the span is not an error: {:?}",
            spans[0].status
        );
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
            ..Default::default()
        };
        let error = Telemetry::init("info", LogFormat::Text, &trace)
            .err()
            .expect("an invalid endpoint must be rejected");
        assert!(
            format!("{error:#}").contains("OTLP span exporter"),
            "{error:#}"
        );
    }

    // Inside a runtime, as the router's `main` is: a client whose exporter is
    // not built must not take the runtime down when it is dropped.
    #[tokio::test]
    async fn an_http_exporter_that_cannot_be_built_is_an_error() {
        let _lock = test_lock();
        let trace = TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some("not a url".into()),
            otlp_traces_protocol: Some(OtlpProtocol::HttpProtobuf),
            ..Default::default()
        };
        let error = Telemetry::init("info", LogFormat::Text, &trace)
            .err()
            .expect("an invalid endpoint must be rejected");
        assert!(
            format!("{error:#}").contains("OTLP span exporter"),
            "{error:#}"
        );
    }

    /// The sampler ratio is checked before the exporter is built, as it is
    /// when the rest of the configuration is validated.
    #[tokio::test]
    async fn a_ratio_out_of_range_is_rejected_before_the_exporter() {
        let _lock = test_lock();
        let trace = TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: Some("not a url".into()),
            trace_sampler_ratio: Some(1.5),
            ..Default::default()
        };
        let error = Telemetry::init("info", LogFormat::Text, &trace)
            .err()
            .expect("a ratio above 1.0 must be rejected");
        assert!(
            format!("{error:#}").contains("--trace-sampler-ratio must be between 0.0 and 1.0"),
            "{error:#}"
        );
    }
}
