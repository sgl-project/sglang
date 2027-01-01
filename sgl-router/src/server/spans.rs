// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Request spans for [`crate::telemetry`]: the root span of each inbound HTTP
//! or gRPC exchange, the trace context forwarded to workers, and the trace
//! ids on the access log.
//!
//! Every span here is an ordinary `tracing` span. A span is created only when
//! the configured [`TraceLevel`] reaches the span's level, so with export
//! off nothing is created; the access log then carries `-` for its trace and
//! span id fields, which it always has.

use crate::config::TraceLevel;
use axum::body::{Body, Bytes, HttpBody};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Uri};
use http_body::{Frame, SizeHint};
use opentelemetry::propagation::{Extractor, Injector};
use opentelemetry::trace::{Status, TraceContextExt};
use opentelemetry::KeyValue;
use sgl_kv_indexer::{PrefixIndexError, PrefixOutcome};
use std::borrow::Cow;
use std::pin::Pin;
use std::sync::atomic::{AtomicU8, Ordering};
use std::task::{Context, Poll};
use std::time::Instant;
use tracing::Span;
use tracing_opentelemetry::OpenTelemetrySpanExt;

/// The names of the attributes the router records, on spans and on the
/// resource: the OpenTelemetry semantic conventions' own, and the router's,
/// which are namespaced `sgl_router.`.
pub(crate) mod attr {
    // OpenTelemetry semantic conventions.
    pub const ERROR_TYPE: &str = "error.type";
    pub const GEN_AI_REQUEST_MODEL: &str = "gen_ai.request.model";
    pub const HTTP_REQUEST_METHOD: &str = "http.request.method";
    pub const HTTP_RESPONSE_STATUS_CODE: &str = "http.response.status_code";
    pub const HTTP_ROUTE: &str = "http.route";
    pub const PROCESS_PID: &str = "process.pid";
    pub const RPC_METHOD: &str = "rpc.method";
    pub const RPC_STATUS_CODE: &str = "rpc.status_code";
    pub const RPC_SYSTEM_NAME: &str = "rpc.system.name";
    pub const SERVER_ADDRESS: &str = "server.address";
    pub const SERVER_PORT: &str = "server.port";
    pub const SERVICE_VERSION: &str = "service.version";
    pub const URL_FULL: &str = "url.full";
    pub const URL_PATH: &str = "url.path";
    pub const URL_QUERY: &str = "url.query";
    pub const URL_SCHEME: &str = "url.scheme";

    // The router's own.
    pub const CONVERT_FROM: &str = "sgl_router.convert.from";
    pub const CONVERT_TO: &str = "sgl_router.convert.to";
    pub const DECODE_ADMIT_OUTCOME: &str = "sgl_router.decode_admit.outcome";
    pub const ENDPOINT: &str = "sgl_router.endpoint";
    pub const PD_BOOTSTRAP_ROOM: &str = "sgl_router.pd.bootstrap_room";
    pub const POLICY: &str = "sgl_router.policy";
    pub const PREFILL_WORKER_URL: &str = "sgl_router.prefill.worker.url";
    pub const PREFIX_MATCHED_BLOCKS: &str = "sgl_router.prefix.matched_blocks";
    pub const PREFIX_QUERY_BLOCKS: &str = "sgl_router.prefix.query_blocks";
    pub const REQUEST_INPUT_TOKENS: &str = "sgl_router.request.input_tokens";
    pub const REQUEST_RID: &str = "sgl_router.request.rid";
    pub const SELECT_ATTEMPT: &str = "sgl_router.select.attempt";
    pub const STREAM_OUTCOME: &str = "sgl_router.stream.outcome";
    pub const TIME_TO_FIRST_TOKEN_MS: &str = "sgl_router.time_to_first_token_ms";
    pub const WORKER_URL: &str = "sgl_router.worker.url";
}

/// The configured trace level. 0 exports nothing.
static LEVEL: AtomicU8 = AtomicU8::new(0);

/// Held by tests that set `LEVEL` or install a subscriber, which are
/// process-wide.
#[cfg(test)]
pub(crate) static TELEMETRY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Install the level every stage is compared with.
pub(crate) fn set_level(level: TraceLevel) {
    LEVEL.store(level as u8, Ordering::SeqCst);
}

pub(crate) fn level() -> u8 {
    LEVEL.load(Ordering::Relaxed)
}

/// The root span of an HTTP exchange. A request that arrives with a
/// `traceparent` continues that trace. Infra paths are not given a span.
pub fn http_span(method: &Method, uri: &Uri, route: &str, headers: &HeaderMap) -> Span {
    if !exporting() {
        return Span::none();
    }
    let mut attributes = vec![
        KeyValue::new(attr::HTTP_REQUEST_METHOD, method.to_string()),
        KeyValue::new(attr::URL_PATH, uri.path().to_string()),
        KeyValue::new(attr::URL_SCHEME, forwarded_scheme(headers).into_owned()),
        KeyValue::new(attr::HTTP_ROUTE, route.to_string()),
    ];
    if let Some(query) = uri.query() {
        attributes.push(KeyValue::new(attr::URL_QUERY, query.to_string()));
    }
    with_inbound_context(
        tracing::info_span!("router.http", otel.kind = "server"),
        headers,
        attributes,
    )
}

/// The scheme the request arrived with. The router's own listener is plain
/// HTTP; a proxy in front of it says what the client used, in the `proto`
/// parameter of the first `Forwarded` element or in `X-Forwarded-Proto`.
fn forwarded_scheme(headers: &HeaderMap) -> Cow<'_, str> {
    let forwarded = headers
        .get("forwarded")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value.split(',').next()?.split(';').find_map(|parameter| {
                let (name, value) = parameter.split_once('=')?;
                name.trim()
                    .eq_ignore_ascii_case("proto")
                    .then(|| value.trim().trim_matches('"'))
            })
        });
    forwarded
        .or_else(|| {
            headers
                .get("x-forwarded-proto")
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.split(',').next())
                .map(str::trim)
        })
        .filter(|scheme| {
            scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        })
        .map(|scheme| Cow::Owned(scheme.to_ascii_lowercase()))
        .unwrap_or(Cow::Borrowed("http"))
}

/// The attributes an HTTP client span requires: the method the router sends
/// with, and the URL of `worker_url` joined with `path`. `url.full` never
/// carries the credentials a worker URL may hold.
pub fn http_client_attributes(worker_url: &str, path: &str) -> Vec<KeyValue> {
    let mut attributes = vec![KeyValue::new(attr::HTTP_REQUEST_METHOD, "POST")];
    let Ok(mut url) = reqwest::Url::parse(worker_url).and_then(|base| base.join(path)) else {
        return attributes;
    };
    let _ = url.set_username("");
    let _ = url.set_password(None);
    if let Some(host) = url.host_str() {
        // An IPv6 literal's brackets are not part of the address.
        let host = host.trim_start_matches('[').trim_end_matches(']');
        attributes.push(KeyValue::new(attr::SERVER_ADDRESS, host.to_owned()));
    }
    if let Some(port) = url.port_or_known_default() {
        attributes.push(KeyValue::new(attr::SERVER_PORT, i64::from(port)));
    }
    attributes.push(KeyValue::new(attr::URL_FULL, url.to_string()));
    attributes
}

/// The root span of a served `SglangService` RPC. `route` is the path of the
/// RPC, `/package.Service/Method`.
pub fn grpc_span(route: &str, headers: &HeaderMap) -> Span {
    if !exporting() {
        return Span::none();
    }
    with_inbound_context(
        tracing::info_span!("router.grpc", otel.kind = "server"),
        headers,
        [
            KeyValue::new(attr::RPC_SYSTEM_NAME, "grpc"),
            KeyValue::new(attr::RPC_METHOD, route.trim_start_matches('/').to_string()),
        ],
    )
}

/// The attributes a gRPC client span requires: the system, the fully qualified
/// method, and where the call goes as far as `endpoint` says.
pub fn grpc_client_attributes(method: &str, endpoint: Option<&str>) -> Vec<KeyValue> {
    let mut attributes = vec![
        KeyValue::new(attr::RPC_SYSTEM_NAME, "grpc"),
        KeyValue::new(attr::RPC_METHOD, method.to_owned()),
    ];
    let Some(endpoint) = endpoint else {
        return attributes;
    };
    match reqwest::Url::parse(endpoint) {
        Ok(url) if url.host_str().is_some() => {
            // An IPv6 literal's brackets are not part of the address.
            let host = url.host_str().unwrap_or_default();
            let host = host.trim_start_matches('[').trim_end_matches(']');
            attributes.push(KeyValue::new(attr::SERVER_ADDRESS, host.to_owned()));
            // A port the target leaves out is not invented.
            if let Some(port) = url.port() {
                attributes.push(KeyValue::new(attr::SERVER_PORT, i64::from(port)));
            }
        }
        // A target that names no host, such as a `unix:` socket, is recorded as
        // it is configured.
        _ => attributes.push(KeyValue::new(attr::SERVER_ADDRESS, endpoint.to_owned())),
    }
    attributes
}

fn with_inbound_context(
    span: Span,
    headers: &HeaderMap,
    attributes: impl IntoIterator<Item = KeyValue>,
) -> Span {
    let parent = opentelemetry::global::get_text_map_propagator(|propagator| {
        propagator.extract(&HeaderExtractor(headers))
    });
    let _ = span.set_parent(parent);
    for attribute in attributes {
        span.set_attribute(attribute.key, attribute.value);
    }
    span
}

/// A span for one stage of handling a request, under the request's root span,
/// of the OpenTelemetry kind `kind` (`internal`, `client`, ...). It exists
/// only when the configured trace level reaches `level`, the stage's level
/// from 1 to 3; otherwise it is `Span::none()` and the stages inside it join
/// the nearest exported ancestor.
macro_rules! stage_span {
    ($name:literal, $kind:literal, $level:literal) => {
        if $crate::server::spans::level() >= $level {
            tracing::info_span!($name, otel.kind = $kind)
        } else {
            tracing::Span::none()
        }
    };
}

pub(crate) use stage_span;

/// Whether spans are exported at all.
pub(crate) fn exporting() -> bool {
    level() > 0
}

/// Whether an [`abort_span`] would exist: its stage is level 2. Callers that
/// capture state for one ahead of time skip the capture below that level.
pub(crate) fn abort_stage_enabled() -> bool {
    level() >= 2
}

/// The formats a [`convert_span`] names. The router routes
/// [`CHAT_COMPLETIONS`], the chat completions body it forwards to a worker,
/// and converts to and from [`OPENAI_RESPONSES`] and [`ANTHROPIC_MESSAGES`].
pub const CHAT_COMPLETIONS: &str = "chat.completions";
pub const OPENAI_RESPONSES: &str = "openai.responses";
pub const ANTHROPIC_MESSAGES: &str = "anthropic.messages";

/// The span of one conversion between the format of API `from` and that of
/// `to`.
pub fn convert_span(from: &'static str, to: &'static str) -> Span {
    let span = stage_span!("router.convert", "internal", 3);
    if !span.is_none() {
        span.set_attribute(attr::CONVERT_FROM, from);
        span.set_attribute(attr::CONVERT_TO, to);
    }
    span
}

/// Record a failed stage on its span: the status its error answers with.
pub fn set_stage_error(span: &Span, error: Option<&crate::server::error::ApiError>) {
    if let Some(error) = error {
        set_response_status(span, error.status_code().as_u16());
    }
}

/// The span of the request that cancels a worker's engine request `rid`,
/// which the router sends once it has stopped waiting for the request. Its
/// parent is `parent`, the span the cancelled request was sent under, which
/// may have ended by then.
pub fn abort_span(parent: &Span, attributes: impl IntoIterator<Item = KeyValue>) -> Span {
    if level() < 2 {
        return Span::none();
    }
    let span = tracing::info_span!("router.abort", otel.kind = "client");
    let _ = span.set_parent(parent.context());
    for attribute in attributes {
        span.set_attribute(attribute.key, attribute.value);
    }
    span
}

/// The status the router answered with, as a span attribute.
pub fn set_response_status(span: &Span, status: u16) {
    if !exporting() {
        return;
    }
    span.set_attribute(attr::HTTP_RESPONSE_STATUS_CODE, i64::from(status));
    if status >= 500 {
        span.set_attribute(attr::ERROR_TYPE, status.to_string());
        span.set_status(Status::error(""));
    }
}

/// The status a worker answered the router's call with, as a span attribute
/// of that call's span: there a 4xx is an error of the call as well.
pub fn set_client_response_status(span: &Span, status: u16) {
    if !exporting() {
        return;
    }
    span.set_attribute(attr::HTTP_RESPONSE_STATUS_CODE, i64::from(status));
    if status >= 400 {
        span.set_attribute(attr::ERROR_TYPE, status.to_string());
        span.set_status(Status::error(""));
    }
}

/// A call to a worker that failed without a status code that shows it:
/// `error_type` is the class of the failure.
pub fn set_client_error(span: &Span, error_type: impl Into<opentelemetry::Value>) {
    if !exporting() {
        return;
    }
    span.set_attribute(attr::ERROR_TYPE, error_type);
    span.set_status(Status::error(""));
}

/// The canonical name of a gRPC status code, which tonic's own `Display`
/// spells out as a sentence.
pub fn grpc_code_name(code: tonic::Code) -> &'static str {
    match code {
        tonic::Code::Ok => "OK",
        tonic::Code::Cancelled => "CANCELLED",
        tonic::Code::Unknown => "UNKNOWN",
        tonic::Code::InvalidArgument => "INVALID_ARGUMENT",
        tonic::Code::DeadlineExceeded => "DEADLINE_EXCEEDED",
        tonic::Code::NotFound => "NOT_FOUND",
        tonic::Code::AlreadyExists => "ALREADY_EXISTS",
        tonic::Code::PermissionDenied => "PERMISSION_DENIED",
        tonic::Code::ResourceExhausted => "RESOURCE_EXHAUSTED",
        tonic::Code::FailedPrecondition => "FAILED_PRECONDITION",
        tonic::Code::Aborted => "ABORTED",
        tonic::Code::OutOfRange => "OUT_OF_RANGE",
        tonic::Code::Unimplemented => "UNIMPLEMENTED",
        tonic::Code::Internal => "INTERNAL",
        tonic::Code::Unavailable => "UNAVAILABLE",
        tonic::Code::DataLoss => "DATA_LOSS",
        tonic::Code::Unauthenticated => "UNAUTHENTICATED",
    }
}

/// The class of a failed lookup in the KV index.
fn prefix_index_error_type(error: &PrefixIndexError) -> &'static str {
    match error {
        PrefixIndexError::Unreachable => "kv_index_unreachable",
        PrefixIndexError::Timeout => "kv_index_timeout",
        PrefixIndexError::Overloaded => "kv_index_overloaded",
        PrefixIndexError::QueryTooLarge => "kv_index_query_too_large",
        PrefixIndexError::Rejected(code) => grpc_code_name(*code),
    }
}

/// The span of one lookup of the prompt's cached prefix in the KV index
/// (`kind` `client`) or in the local radix tree (`internal`). `endpoint` is
/// where the remote index answers, when it is known.
pub fn prefix_lookup_span(kind: &'static str, endpoint: Option<&str>) -> Span {
    if level() < 2 {
        return Span::none();
    }
    let span = tracing::info_span!("router.prefix_lookup", otel.kind = kind);
    if kind == "client" {
        for attribute in grpc_client_attributes(KV_INDEX_RPC, endpoint) {
            span.set_attribute(attribute.key, attribute.value);
        }
    }
    span
}

/// The RPC a remote KV index answers a prefix lookup with.
const KV_INDEX_RPC: &str = "kv_indexer.v1.KVIndexer/MatchExternalKvPrefix";

/// What a lookup of the prompt's cached prefix answered, on the lookup's span:
/// the blocks the prompt was split into, the longest prefix any one worker
/// holds, and whether the KV index answered at all. A lookup in the remote
/// index (`kind` `client`) also records the gRPC status code of its RPC, as far
/// as the index's client kept it.
pub fn set_prefix_lookup(
    span: &Span,
    kind: &'static str,
    query_blocks: usize,
    outcome: Result<&PrefixOutcome, &PrefixIndexError>,
) {
    if span.is_none() {
        return;
    }
    span.set_attribute(attr::PREFIX_QUERY_BLOCKS, query_blocks as i64);
    match outcome {
        Ok(PrefixOutcome::Matched {
            best_prefix_blocks, ..
        }) => span.set_attribute(attr::PREFIX_MATCHED_BLOCKS, i64::from(*best_prefix_blocks)),
        Ok(PrefixOutcome::Empty) => {}
        Err(error) => {
            span.set_attribute(attr::ERROR_TYPE, prefix_index_error_type(error));
            span.set_status(Status::error(""));
        }
    }
    if kind == "client" {
        let code = match outcome {
            Ok(_) => Some(tonic::Code::Ok),
            Err(PrefixIndexError::Rejected(code)) => Some(*code),
            Err(_) => None,
        };
        if let Some(code) = code {
            span.set_attribute(attr::RPC_STATUS_CODE, grpc_code_name(code));
        }
    }
}

/// The time from the request's arrival to the first token of its response,
/// as an attribute of the request's root span.
pub fn record_time_to_first_token(span: &Span, request_started_at: Instant) {
    if !exporting() {
        return;
    }
    span.set_attribute(
        attr::TIME_TO_FIRST_TOKEN_MS,
        request_started_at.elapsed().as_millis() as i64,
    );
}

/// How a streamed response ended, as an attribute of the request's root span.
/// Every outcome but `ok` is an error, classified by that same outcome.
pub fn set_stream_outcome(span: &Span, outcome: &'static str) {
    if !exporting() {
        return;
    }
    span.set_attribute(attr::STREAM_OUTCOME, outcome);
    if outcome != "ok" {
        span.set_attribute(attr::ERROR_TYPE, outcome);
        span.set_status(Status::error(""));
    }
}

/// The gRPC status the router answered with, as a span attribute: of the
/// codes, only the ones that are the server's own failures are errors of the
/// span.
pub fn set_grpc_status(span: &Span, code: tonic::Code) {
    if !exporting() {
        return;
    }
    span.set_attribute(attr::RPC_STATUS_CODE, grpc_code_name(code));
    if matches!(
        code,
        tonic::Code::Unknown
            | tonic::Code::DeadlineExceeded
            | tonic::Code::Unimplemented
            | tonic::Code::Internal
            | tonic::Code::Unavailable
            | tonic::Code::DataLoss
    ) {
        span.set_attribute(attr::ERROR_TYPE, grpc_code_name(code));
        span.set_status(Status::error(""));
    }
}

/// The gRPC status a call to a worker ended with, on the client span of that
/// call: every code but `OK` is an error of the call.
pub fn set_grpc_client_status(span: &Span, code: tonic::Code) {
    if !exporting() {
        return;
    }
    span.set_attribute(attr::RPC_STATUS_CODE, grpc_code_name(code));
    if code != tonic::Code::Ok {
        span.set_attribute(attr::ERROR_TYPE, grpc_code_name(code));
        span.set_status(Status::error(""));
    }
}

/// Replace the caller's `traceparent`/`tracestate` with the context of the
/// span the request is sent under, so the worker's spans join the router's,
/// and pass the request's `baggage` along. Does nothing when the current
/// span has no trace context, which leaves the caller's headers as they are.
pub fn inject_trace_context(headers: &mut HeaderMap) {
    let context = Span::current().context();
    if !context.span().span_context().is_valid() {
        return;
    }
    opentelemetry::global::get_text_map_propagator(|propagator| {
        propagator.inject_context(&context, &mut HeaderInjector(headers));
    });
    if headers
        .get("tracestate")
        .is_some_and(|value| value.as_bytes().is_empty())
    {
        headers.remove("tracestate");
    }
}

/// The trace and span ids of `span` for the access log, `-` when it has none.
pub fn trace_ids(span: &Span) -> TraceIds {
    let context = span.context().span().span_context().clone();
    TraceIds {
        trace_id: context.is_valid().then(|| context.trace_id().to_string()),
        span_id: context.is_valid().then(|| context.span_id().to_string()),
    }
}

#[derive(Debug, Default)]
pub struct TraceIds {
    trace_id: Option<String>,
    span_id: Option<String>,
}

impl TraceIds {
    pub fn trace_id(&self) -> Cow<'_, str> {
        self.trace_id.as_deref().unwrap_or("-").into()
    }

    pub fn span_id(&self) -> Cow<'_, str> {
        self.span_id.as_deref().unwrap_or("-").into()
    }
}

struct HeaderExtractor<'a>(&'a HeaderMap);

impl Extractor for HeaderExtractor<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|value| value.to_str().ok())
    }

    fn keys(&self) -> Vec<&str> {
        self.0.keys().map(|name| name.as_str()).collect()
    }
}

struct HeaderInjector<'a>(&'a mut HeaderMap<HeaderValue>);

impl Injector for HeaderInjector<'_> {
    fn set(&mut self, key: &str, value: String) {
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(key.as_bytes()),
            HeaderValue::from_str(&value),
        ) {
            self.0.insert(name, value);
        }
    }
}

/// A response body that holds `span` until its last frame is yielded or the
/// body is dropped, so a streaming response's span covers the stream.
struct TracedBody {
    inner: Body,
    _span: Span,
}

pub fn trace_body(body: Body, span: Span) -> Body {
    if span.is_none() {
        return body;
    }
    Body::new(TracedBody {
        inner: body,
        _span: span,
    })
}

impl HttpBody for TracedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.get_mut().inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    // The level is process-wide: a test holds the lock until it ends.
    #![allow(clippy::await_holding_lock)]

    use super::*;
    use opentelemetry::propagation::TextMapPropagator;
    use opentelemetry::trace::{SpanContext, SpanId, TraceId};
    use opentelemetry_sdk::propagation::TraceContextPropagator;
    use opentelemetry_sdk::trace::{SdkTracerProvider, SpanData, SpanExporter};
    use std::future::Future;
    use std::sync::{Arc, Mutex};
    use tracing::Instrument;
    use tracing_subscriber::layer::SubscriberExt;

    const CALLER_TRACEPARENT: &str = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";

    #[derive(Debug, Clone, Default)]
    pub(crate) struct RecordingExporter(Arc<Mutex<Vec<SpanData>>>);

    impl SpanExporter for RecordingExporter {
        fn export(
            &self,
            spans: Vec<SpanData>,
        ) -> impl Future<Output = opentelemetry_sdk::error::OTelSdkResult> + Send {
            self.0.lock().unwrap().extend(spans);
            futures::future::ready(Ok(()))
        }
    }

    impl RecordingExporter {
        pub(crate) fn spans(&self) -> Vec<SpanData> {
            self.0.lock().unwrap().clone()
        }
    }

    /// A thread-local subscriber with the layer the router installs,
    /// exporting to the returned `RecordingExporter`. The returned lock is
    /// held for the test's duration: the trace level is process-wide.
    pub(crate) fn otel_subscriber() -> (
        tracing::subscriber::DefaultGuard,
        std::sync::MutexGuard<'static, ()>,
        SdkTracerProvider,
        RecordingExporter,
    ) {
        opentelemetry::global::set_text_map_propagator(TraceContextPropagator::new());
        let lock = TELEMETRY_TEST_LOCK.lock().unwrap();
        set_level(TraceLevel::All);
        let exporter = RecordingExporter::default();
        let provider = SdkTracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let subscriber =
            tracing_subscriber::registry().with(crate::telemetry::otel_layer(&provider));
        (
            tracing::subscriber::set_default(subscriber),
            lock,
            provider,
            exporter,
        )
    }

    /// The harness exports what the router's layer exports: DEBUG chatter
    /// inside a span is not part of the exported span.
    #[test]
    fn a_debug_event_inside_a_span_is_not_exported() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        {
            let span = tracing::info_span!("router.dispatch");
            let _entered = span.enter();
            tracing::debug!("the worker sent a chunk");
        }
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(spans.len(), 1, "one span per test");
        assert_eq!(
            spans[0].events.iter().count(),
            0,
            "the DEBUG event is not exported"
        );
    }

    /// An event the layer does record is exported, so the harness is not
    /// passing the test above by dropping every event.
    #[test]
    fn an_info_event_inside_a_span_is_exported() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        {
            let span = tracing::info_span!("router.dispatch");
            let _entered = span.enter();
            tracing::info!("the worker answered");
        }
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(spans.len(), 1, "one span per test");
        assert_eq!(
            spans[0].events.iter().count(),
            1,
            "the event is on the span"
        );
    }

    /// The layer records a warning as well: it records INFO and WARN events.
    #[test]
    fn a_warning_inside_a_span_is_exported() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        {
            let span = tracing::info_span!("router.dispatch");
            let _entered = span.enter();
            tracing::warn!("the worker is slow");
        }
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(spans.len(), 1, "one span per test");
        assert_eq!(
            spans[0].events.iter().count(),
            1,
            "the warning is on the span"
        );
    }

    fn headers(pairs: &[(&'static str, String)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.insert(
                HeaderName::from_static(name),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        headers
    }

    /// The W3C propagator's view of `headers`.
    fn context_of(headers: &HeaderMap) -> SpanContext {
        TraceContextPropagator::new()
            .extract(&HeaderExtractor(headers))
            .span()
            .span_context()
            .clone()
    }

    pub(crate) fn attribute<'a>(span: &'a SpanData, key: &str) -> Option<&'a opentelemetry::Value> {
        span.attributes
            .iter()
            .find(|kv| kv.key.as_str() == key)
            .map(|kv| &kv.value)
    }

    #[test]
    fn inbound_trace_context_is_read_from_the_headers() {
        let valid = headers(&[("traceparent", CALLER_TRACEPARENT.into())]);
        let context = context_of(&valid);
        assert!(context.is_valid() && context.is_sampled());
        assert_eq!(
            context.trace_id(),
            TraceId::from_hex("0af7651916cd43dd8448eb211c80319c").unwrap()
        );
        assert_eq!(
            context.span_id(),
            SpanId::from_hex("b7ad6b7169203331").unwrap()
        );

        // Malformed and absent headers both leave no parent.
        let malformed = headers(&[("traceparent", "not-a-traceparent".into())]);
        assert!(!context_of(&malformed).is_valid());
        assert!(!context_of(&HeaderMap::new()).is_valid());
    }

    /// One HTTP request end to end: the root span continues the caller's
    /// trace, a span inside the handler is its child and is what the worker
    /// receives as parent, and the root span is exported only once the
    /// response body has ended.
    #[tokio::test]
    async fn a_request_continues_the_callers_trace_until_its_body_ends() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let caller_trace = TraceId::from_hex("0af7651916cd43dd8448eb211c80319c").unwrap();
        let caller_span = SpanId::from_hex("b7ad6b7169203331").unwrap();

        let root = http_span(
            &Method::POST,
            &Uri::from_static("/v1/chat/completions"),
            "/v1/chat/completions",
            &headers(&[("traceparent", CALLER_TRACEPARENT.into())]),
        );
        let handler = async {
            let child = tracing::info_span!("router.dispatch");
            let _entered = child.enter();
            let mut outbound = HeaderMap::new();
            inject_trace_context(&mut outbound);
            (outbound, child.context().span().span_context().span_id())
        }
        .instrument(root.clone());
        let (outbound, child_span) = handler.await;
        set_response_status(&root, 200);

        let root_context = root.context().span().span_context().clone();
        assert_eq!(root_context.trace_id(), caller_trace);
        assert!(root_context.is_sampled(), "a sampled caller is sampled");
        // The worker's spans hang off the span the request was sent under.
        let sent = context_of(&outbound);
        assert_eq!(sent.trace_id(), caller_trace);
        assert_eq!(sent.span_id(), child_span);
        assert!(sent.is_sampled());

        let (frames, stream) = futures::channel::mpsc::channel::<Result<Bytes, axum::Error>>(1);
        let body = trace_body(Body::from_stream(stream), root.clone());
        drop(root);
        provider.force_flush().unwrap();
        assert!(
            !exported
                .spans()
                .iter()
                .any(|span| span.name == "router.http"),
            "an open response body must keep the root span open: {:?}",
            exported.spans()
        );

        drop(frames);
        let mut stream = body.into_data_stream();
        assert!(
            futures::StreamExt::next(&mut stream).await.is_none(),
            "the wrapper must end with the inner body"
        );
        drop(stream);
        provider.force_flush().unwrap();

        let spans = exported.spans();
        let names: Vec<_> = spans.iter().map(|span| span.name.to_string()).collect();
        assert_eq!(names, ["router.dispatch", "router.http"]);
        let dispatch = &spans[0];
        assert_eq!(dispatch.parent_span_id, root_context.span_id());
        assert_eq!(dispatch.span_context.span_id(), child_span);
        let http = &spans[1];
        assert_eq!(http.parent_span_id, caller_span);
        assert!(http.parent_span_is_remote);
        assert_eq!(
            attribute(http, "http.request.method"),
            Some(&opentelemetry::Value::from("POST"))
        );
        assert_eq!(
            attribute(http, "http.response.status_code"),
            Some(&opentelemetry::Value::from(200i64))
        );
        assert!(matches!(http.status, Status::Unset));
    }

    /// A 5xx marks the span as an error, so a trace backend can flag it.
    #[test]
    fn a_server_error_sets_the_span_status_to_error() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let root = http_span(
            &Method::POST,
            &Uri::from_static("/generate"),
            "/generate",
            &HeaderMap::new(),
        );
        set_response_status(&root, 503);
        drop(root);
        provider.force_flush().unwrap();
        assert!(matches!(exported.spans()[0].status, Status::Error { .. }));
    }

    /// The class of an error is an attribute of its own: the status code that
    /// shows it, as a string.
    #[test]
    fn an_error_is_classified_by_the_status_code_that_shows_it() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let uri = Uri::from_static("/generate");
        let span = |status: u16, client: bool| {
            let span = http_span(&Method::POST, &uri, "/generate", &HeaderMap::new());
            if client {
                set_client_response_status(&span, status);
            } else {
                set_response_status(&span, status);
            }
            span
        };
        let cases = [
            (span(200, false), None),
            (span(404, false), None),
            (span(503, false), Some("503")),
            (span(200, true), None),
            (span(400, true), Some("400")),
            (span(502, true), Some("502")),
        ];
        let expected: Vec<Option<&str>> = cases.iter().map(|(_, error_type)| *error_type).collect();
        drop(cases);
        provider.force_flush().unwrap();
        assert_eq!(exported.spans().len(), expected.len(), "one span per case");
        for (span, error_type) in exported.spans().iter().zip(&expected) {
            assert_eq!(
                attribute(span, "error.type"),
                error_type.map(opentelemetry::Value::from).as_ref(),
                "{:?}",
                span.attributes
            );
        }
    }

    /// A lookup in the KV index that failed is classified by what went wrong,
    /// and one that answered is no error.
    #[test]
    fn a_failed_prefix_lookup_is_classified_by_what_went_wrong() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let cases = [
            (PrefixIndexError::Unreachable, "kv_index_unreachable"),
            (PrefixIndexError::Timeout, "kv_index_timeout"),
            (PrefixIndexError::Overloaded, "kv_index_overloaded"),
            (PrefixIndexError::QueryTooLarge, "kv_index_query_too_large"),
            (
                PrefixIndexError::Rejected(tonic::Code::InvalidArgument),
                "INVALID_ARGUMENT",
            ),
        ];
        let spans: Vec<_> = cases
            .iter()
            .map(|(error, _)| {
                let span = prefix_lookup_span("client", None);
                set_prefix_lookup(&span, "client", 1, Err(error));
                span
            })
            .collect();
        let answered = prefix_lookup_span("client", None);
        set_prefix_lookup(&answered, "client", 1, Ok(&PrefixOutcome::Empty));
        drop((spans, answered));
        provider.force_flush().unwrap();
        let exported = exported.spans();
        assert_eq!(exported.len(), cases.len() + 1, "one span per lookup");
        for (span, (_, error_type)) in exported.iter().zip(&cases) {
            assert_eq!(
                attribute(span, "error.type"),
                Some(&opentelemetry::Value::from(*error_type)),
                "{:?}",
                span.attributes
            );
            assert!(matches!(span.status, Status::Error { .. }));
        }
        assert_eq!(attribute(&exported[cases.len()], "error.type"), None);
        assert!(matches!(exported[cases.len()].status, Status::Unset));
    }

    /// The class of a gRPC error is the canonical name of its code.
    #[test]
    fn a_grpc_error_is_classified_by_the_name_of_its_code() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let failed = grpc_span("/sglang.api.v1.SglangService/Generate", &HeaderMap::new());
        set_grpc_status(&failed, tonic::Code::Unavailable);
        let ok = grpc_span("/sglang.api.v1.SglangService/Generate", &HeaderMap::new());
        set_grpc_status(&ok, tonic::Code::Ok);
        drop((failed, ok));
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(
            attribute(&spans[0], "error.type"),
            Some(&opentelemetry::Value::from("UNAVAILABLE"))
        );
        assert_eq!(attribute(&spans[1], "error.type"), None);
    }

    /// A stream that did not end well is recorded on the request's span, and
    /// marks it as an error.
    #[test]
    fn a_failed_stream_is_recorded_on_the_request_span() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let root = http_span(
            &Method::POST,
            &Uri::from_static("/generate"),
            "/generate",
            &HeaderMap::new(),
        );
        set_stream_outcome(&root, "ok");
        drop(root);
        let root = http_span(
            &Method::POST,
            &Uri::from_static("/generate"),
            "/generate",
            &HeaderMap::new(),
        );
        set_stream_outcome(&root, "upstream_error");
        drop(root);
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(
            attribute(&spans[0], "sgl_router.stream.outcome"),
            Some(&opentelemetry::Value::from("ok"))
        );
        assert_eq!(attribute(&spans[0], "error.type"), None);
        assert!(matches!(spans[0].status, Status::Unset));
        assert_eq!(
            attribute(&spans[1], "sgl_router.stream.outcome"),
            Some(&opentelemetry::Value::from("upstream_error"))
        );
        assert_eq!(
            attribute(&spans[1], "error.type"),
            Some(&opentelemetry::Value::from("upstream_error"))
        );
        assert!(matches!(spans[1].status, Status::Error { .. }));
    }

    /// An outcome whose name already says it is a stream outcome keeps that
    /// name: `error.type` is the outcome the stream-outcome metric counts.
    #[test]
    fn an_in_band_error_event_is_classified_by_its_outcome_name() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let root = http_span(
            &Method::POST,
            &Uri::from_static("/generate"),
            "/generate",
            &HeaderMap::new(),
        );
        set_stream_outcome(&root, "stream_error_event");
        drop(root);
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(
            attribute(&spans[0], "error.type"),
            Some(&opentelemetry::Value::from("stream_error_event"))
        );
    }

    /// Each stage exists from its level up, and level 0 exports nothing.
    #[test]
    fn stages_exist_from_their_level_up() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        // The stages a level creates, and the spans that reach the exporter,
        // in the order they end.
        let cases: [(TraceLevel, &[&str], &[&str]); 4] = [
            (TraceLevel::Off, &[], &[]),
            (
                TraceLevel::WorkerCalls,
                &["router.dispatch"],
                &["router.dispatch", "router.http"],
            ),
            (
                TraceLevel::Stages,
                &["router.dispatch", "router.select"],
                &["router.dispatch", "router.select", "router.http"],
            ),
            (
                TraceLevel::All,
                &["router.dispatch", "router.select", "router.convert"],
                &[
                    "router.dispatch",
                    "router.select",
                    "router.convert",
                    "router.http",
                ],
            ),
        ];
        for (level, stages, expected) in cases {
            set_level(level);
            let before = exported.spans().len();
            let root = http_span(
                &Method::POST,
                &Uri::from_static("/generate"),
                "/generate",
                &HeaderMap::new(),
            );
            let root_span_id = root.context().span().span_context().span_id();
            let created = {
                let _entered = root.enter();
                (
                    stage_span!("router.dispatch", "client", 1),
                    stage_span!("router.select", "internal", 2),
                    stage_span!("router.convert", "internal", 3),
                )
            };
            drop((created, root));
            provider.force_flush().unwrap();

            // Stages end in the order the locals above are dropped, the root last.
            let exported: Vec<_> = exported.spans()[before..].to_vec();
            let names: Vec<_> = exported.iter().map(|span| span.name.to_string()).collect();
            assert_eq!(names, expected, "at level {}", level as u8);
            for span in exported.iter().take(stages.len()) {
                assert_eq!(span.parent_span_id, root_span_id);
            }
        }
    }

    /// The server span of an RPC names the system and the fully qualified
    /// method, and records the status it answered with by name. Only the codes
    /// that are the server's own failures are errors of the span.
    #[test]
    fn the_grpc_status_code_is_the_code_of_the_answer() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let span = |code| {
            let span = grpc_span("/sglang.api.v1.SglangService/Generate", &HeaderMap::new());
            set_grpc_status(&span, code);
            span
        };
        let cases = [
            (span(tonic::Code::Ok), "OK", false),
            (
                span(tonic::Code::InvalidArgument),
                "INVALID_ARGUMENT",
                false,
            ),
            (span(tonic::Code::NotFound), "NOT_FOUND", false),
            (span(tonic::Code::Unknown), "UNKNOWN", true),
            (
                span(tonic::Code::DeadlineExceeded),
                "DEADLINE_EXCEEDED",
                true,
            ),
            (span(tonic::Code::Unimplemented), "UNIMPLEMENTED", true),
            (span(tonic::Code::Internal), "INTERNAL", true),
            (span(tonic::Code::Unavailable), "UNAVAILABLE", true),
            (span(tonic::Code::DataLoss), "DATA_LOSS", true),
        ];
        let expected: Vec<_> = cases
            .iter()
            .map(|(_, name, error)| (*name, *error))
            .collect();
        drop(cases);
        provider.force_flush().unwrap();
        assert_eq!(exported.spans().len(), expected.len(), "one span per code");
        for (span, (name, error)) in exported.spans().iter().zip(&expected) {
            assert_eq!(
                attribute(span, "rpc.system.name"),
                Some(&opentelemetry::Value::from("grpc"))
            );
            assert_eq!(
                attribute(span, "rpc.method"),
                Some(&opentelemetry::Value::from(
                    "sglang.api.v1.SglangService/Generate"
                ))
            );
            assert_eq!(attribute(span, "rpc.system"), None);
            assert_eq!(attribute(span, "rpc.service"), None);
            assert_eq!(attribute(span, "rpc.grpc.status_code"), None);
            assert_eq!(
                attribute(span, "rpc.status_code"),
                Some(&opentelemetry::Value::from(*name)),
                "{:?}",
                span.attributes
            );
            assert_eq!(
                attribute(span, "error.type"),
                error.then(|| opentelemetry::Value::from(*name)).as_ref()
            );
            assert_eq!(matches!(span.status, Status::Error { .. }), *error);
        }
    }

    /// The scheme the request arrived with: the router's own listener is
    /// plain HTTP, a proxy in front of it says otherwise.
    #[test]
    fn the_root_span_records_the_scheme_the_request_arrived_with() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let uri = Uri::from_static("/v1/models");
        let cases = [
            (HeaderMap::new(), "http"),
            (
                headers(&[("forwarded", "for=1.2.3.4;proto=https".into())]),
                "https",
            ),
            (
                headers(&[("forwarded", "proto=https, proto=http".into())]),
                "https",
            ),
            (headers(&[("x-forwarded-proto", "https".into())]), "https"),
            (
                headers(&[
                    ("forwarded", "for=1.2.3.4".into()),
                    ("x-forwarded-proto", "https".into()),
                ]),
                "https",
            ),
            (
                headers(&[
                    ("forwarded", "proto=http".into()),
                    ("x-forwarded-proto", "https".into()),
                ]),
                "http",
            ),
        ];
        let spans: Vec<_> = cases
            .iter()
            .map(|(headers, _)| http_span(&Method::GET, &uri, "/v1/models", headers))
            .collect();
        drop(spans);
        provider.force_flush().unwrap();
        assert_eq!(exported.spans().len(), cases.len(), "one span per request");
        for (span, (_, scheme)) in exported.spans().iter().zip(&cases) {
            assert_eq!(
                attribute(span, "url.scheme"),
                Some(&opentelemetry::Value::from(*scheme)),
                "{:?}",
                span.attributes
            );
        }
    }

    /// A request's query is part of its URL, and is recorded when it has one.
    #[test]
    fn the_root_span_records_the_query_of_the_request() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let without = http_span(
            &Method::GET,
            &Uri::from_static("/v1/models"),
            "/v1/models",
            &HeaderMap::new(),
        );
        let with = http_span(
            &Method::GET,
            &Uri::from_static("/v1/models?limit=1"),
            "/v1/models",
            &HeaderMap::new(),
        );
        drop((without, with));
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(attribute(&spans[0], "url.query"), None);
        assert_eq!(
            attribute(&spans[1], "url.query"),
            Some(&opentelemetry::Value::from("limit=1"))
        );
    }

    /// An HTTP client span names the method the router sends with and the URL
    /// it sends to, without the credentials a worker URL may hold.
    #[test]
    fn a_client_span_names_the_method_and_the_url_it_calls() {
        let called = http_client_attributes("http://worker.example:8080", "/generate");
        assert_eq!(
            called
                .iter()
                .find(|kv| kv.key.as_str() == "http.request.method"),
            Some(&KeyValue::new("http.request.method", "POST"))
        );
        assert_eq!(
            called.iter().find(|kv| kv.key.as_str() == "server.address"),
            Some(&KeyValue::new("server.address", "worker.example"))
        );
        assert_eq!(
            called.iter().find(|kv| kv.key.as_str() == "server.port"),
            Some(&KeyValue::new("server.port", 8080i64))
        );
        assert_eq!(
            called.iter().find(|kv| kv.key.as_str() == "url.full"),
            Some(&KeyValue::new(
                "url.full",
                "http://worker.example:8080/generate"
            ))
        );

        let secret = http_client_attributes("https://user:pass@worker.example", "/abort_request");
        let full = secret
            .iter()
            .find(|kv| kv.key.as_str() == "url.full")
            .expect("the URL the request goes to");
        assert_eq!(
            full.value,
            opentelemetry::Value::from("https://worker.example/abort_request"),
            "a URL carries no credentials"
        );
        assert_eq!(
            secret.iter().find(|kv| kv.key.as_str() == "server.port"),
            Some(&KeyValue::new("server.port", 443i64)),
            "the port of the scheme is named when the URL leaves it out"
        );
    }

    /// A lookup in the remote KV index is a gRPC call, and names its RPC, where
    /// it goes and the code it ended with; a lookup in the local tree is no
    /// call at all.
    #[test]
    fn a_remote_prefix_lookup_names_its_rpc() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let remote = prefix_lookup_span("client", Some("http://indexer:50051"));
        set_prefix_lookup(&remote, "client", 1, Ok(&PrefixOutcome::Empty));
        let rejected = prefix_lookup_span("client", Some("http://indexer:50051"));
        set_prefix_lookup(
            &rejected,
            "client",
            1,
            Err(&PrefixIndexError::Rejected(tonic::Code::InvalidArgument)),
        );
        let local = prefix_lookup_span("internal", None);
        set_prefix_lookup(&local, "internal", 1, Ok(&PrefixOutcome::Empty));
        drop((remote, rejected, local));
        provider.force_flush().unwrap();
        let spans = exported.spans();
        for span in &spans[..2] {
            assert_eq!(
                attribute(span, "rpc.system.name"),
                Some(&opentelemetry::Value::from("grpc"))
            );
            assert_eq!(
                attribute(span, "rpc.method"),
                Some(&opentelemetry::Value::from(
                    "kv_indexer.v1.KVIndexer/MatchExternalKvPrefix"
                ))
            );
            assert_eq!(
                attribute(span, "server.address"),
                Some(&opentelemetry::Value::from("indexer"))
            );
            assert_eq!(
                attribute(span, "server.port"),
                Some(&opentelemetry::Value::from(50051i64))
            );
        }
        assert_eq!(
            attribute(&spans[0], "rpc.status_code"),
            Some(&opentelemetry::Value::from("OK"))
        );
        assert!(matches!(spans[0].status, Status::Unset));
        assert_eq!(
            attribute(&spans[1], "rpc.status_code"),
            Some(&opentelemetry::Value::from("INVALID_ARGUMENT"))
        );
        assert_eq!(
            attribute(&spans[1], "error.type"),
            Some(&opentelemetry::Value::from("INVALID_ARGUMENT"))
        );
        assert!(matches!(spans[1].status, Status::Error { .. }));
        for key in [
            "rpc.system.name",
            "rpc.method",
            "rpc.status_code",
            "server.address",
            "server.port",
        ] {
            assert_eq!(attribute(&spans[2], key), None, "{key}");
        }
    }

    /// A gRPC client span names the system, the fully qualified method, and
    /// where the call goes.
    #[test]
    fn a_grpc_client_span_names_the_rpc_and_where_it_goes() {
        let called = grpc_client_attributes(
            "sglang.api.v1.SglangService/Generate",
            Some("http://10.0.0.1:50051"),
        );
        assert_eq!(
            called
                .iter()
                .find(|kv| kv.key.as_str() == "rpc.system.name"),
            Some(&KeyValue::new("rpc.system.name", "grpc"))
        );
        assert_eq!(
            called.iter().find(|kv| kv.key.as_str() == "rpc.method"),
            Some(&KeyValue::new(
                "rpc.method",
                "sglang.api.v1.SglangService/Generate"
            ))
        );
        assert_eq!(
            called.iter().find(|kv| kv.key.as_str() == "server.address"),
            Some(&KeyValue::new("server.address", "10.0.0.1"))
        );
        assert_eq!(
            called.iter().find(|kv| kv.key.as_str() == "server.port"),
            Some(&KeyValue::new("server.port", 50051i64))
        );

        // A target that names no host is recorded as it is configured.
        let socket = grpc_client_attributes(
            "kv_indexer.v1.KVIndexer/MatchExternalKvPrefix",
            Some("unix:/run/indexer.sock"),
        );
        assert_eq!(
            socket.iter().find(|kv| kv.key.as_str() == "server.address"),
            Some(&KeyValue::new("server.address", "unix:/run/indexer.sock"))
        );
        assert_eq!(
            socket.iter().find(|kv| kv.key.as_str() == "server.port"),
            None
        );

        // A port the target leaves out is not invented.
        let portless = grpc_client_attributes(
            "sglang.api.v1.SglangService/Generate",
            Some("http://engine"),
        );
        assert_eq!(
            portless.iter().find(|kv| kv.key.as_str() == "server.port"),
            None
        );

        // Without a target, where the call goes is unknown.
        let unknown = grpc_client_attributes("sglang.api.v1.SglangService/Generate", None);
        assert_eq!(
            unknown
                .iter()
                .find(|kv| kv.key.as_str() == "server.address"),
            None
        );
    }

    /// Every gRPC code but `OK` is an error of the call the router made.
    #[test]
    fn a_call_to_a_worker_is_an_error_unless_its_grpc_code_is_ok() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let ok = tracing::info_span!("router.dispatch", otel.kind = "client");
        set_grpc_client_status(&ok, tonic::Code::Ok);
        let refused = tracing::info_span!("router.dispatch", otel.kind = "client");
        set_grpc_client_status(&refused, tonic::Code::InvalidArgument);
        drop((ok, refused));
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(
            attribute(&spans[0], "rpc.status_code"),
            Some(&opentelemetry::Value::from("OK"))
        );
        assert_eq!(attribute(&spans[0], "error.type"), None);
        assert!(matches!(spans[0].status, Status::Unset));
        assert_eq!(
            attribute(&spans[1], "rpc.status_code"),
            Some(&opentelemetry::Value::from("INVALID_ARGUMENT"))
        );
        assert_eq!(
            attribute(&spans[1], "error.type"),
            Some(&opentelemetry::Value::from("INVALID_ARGUMENT"))
        );
        assert!(matches!(spans[1].status, Status::Error { .. }));
    }

    /// The description of an error status: what it says beyond the attributes
    /// of the span, which already say what went wrong.
    fn error_description(span: &SpanData) -> &str {
        match &span.status {
            Status::Error { description } => description,
            status => panic!("the span is not an error: {status:?}"),
        }
    }

    /// The description of an error status does not repeat the status code
    /// that shows it.
    #[test]
    fn a_status_description_does_not_repeat_the_status_code() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let uri = Uri::from_static("/generate");
        let server = http_span(&Method::POST, &uri, "/generate", &HeaderMap::new());
        set_response_status(&server, 503);
        let client = http_span(&Method::POST, &uri, "/generate", &HeaderMap::new());
        set_client_response_status(&client, 400);
        drop((server, client));
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(error_description(&spans[0]), "");
        assert_eq!(error_description(&spans[1]), "");
    }

    /// An error that no status code shows is described by its class alone.
    #[test]
    fn a_status_description_does_not_repeat_the_class_of_the_error() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let span = http_span(
            &Method::POST,
            &Uri::from_static("/generate"),
            "/generate",
            &HeaderMap::new(),
        );
        set_client_error(&span, "no_response");
        drop(span);
        provider.force_flush().unwrap();
        assert_eq!(error_description(&exported.spans()[0]), "");
    }

    /// A lookup that failed is described by its class alone.
    #[test]
    fn a_failed_prefix_lookup_is_described_by_its_class_alone() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let span = prefix_lookup_span("client", None);
        set_prefix_lookup(&span, "client", 1, Err(&PrefixIndexError::Timeout));
        drop(span);
        provider.force_flush().unwrap();
        assert_eq!(error_description(&exported.spans()[0]), "");
    }

    /// A stream that did not end well is described by its outcome alone.
    #[test]
    fn a_failed_stream_is_described_by_its_outcome_alone() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let root = http_span(
            &Method::POST,
            &Uri::from_static("/generate"),
            "/generate",
            &HeaderMap::new(),
        );
        set_stream_outcome(&root, "upstream_error");
        drop(root);
        provider.force_flush().unwrap();
        assert_eq!(error_description(&exported.spans()[0]), "");
    }

    /// A gRPC error is described by the name of its code alone.
    #[test]
    fn a_grpc_error_is_described_by_its_code_alone() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let served = grpc_span("/sglang.api.v1.SglangService/Generate", &HeaderMap::new());
        set_grpc_status(&served, tonic::Code::Unavailable);
        let called = tracing::info_span!("router.dispatch", otel.kind = "client");
        set_grpc_client_status(&called, tonic::Code::InvalidArgument);
        drop((served, called));
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(error_description(&spans[0]), "");
        assert_eq!(error_description(&spans[1]), "");
    }

    /// With nothing exported, the caller's headers pass through untouched.
    #[test]
    fn outbound_headers_are_left_alone_without_a_trace_context() {
        let _guard = tracing::subscriber::set_default(tracing_subscriber::registry());
        let mut outbound = headers(&[("traceparent", CALLER_TRACEPARENT.into())]);
        inject_trace_context(&mut outbound);
        assert_eq!(
            context_of(&outbound).span_id(),
            SpanId::from_hex("b7ad6b7169203331").unwrap()
        );
    }

    #[test]
    fn ids_are_absent_without_a_trace_context() {
        let ids = trace_ids(&Span::none());
        assert_eq!(ids.trace_id(), "-");
        assert_eq!(ids.span_id(), "-");
    }
}
