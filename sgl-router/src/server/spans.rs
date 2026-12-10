// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Request spans for [`crate::telemetry`]: the root span of each inbound HTTP
//! or gRPC exchange, the trace context forwarded to workers, and the trace
//! ids on the access log.
//!
//! Every span here is an ordinary `tracing` span. A span is created only when
//! the configured [`TraceLevel`] reaches the span's level, so with export
//! off nothing is created and the log output is unchanged.

use crate::config::TraceLevel;
use axum::body::{Body, Bytes, HttpBody};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method};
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
pub fn http_span(method: &Method, path: &str, route: &str, headers: &HeaderMap) -> Span {
    if !exporting() {
        return Span::none();
    }
    with_inbound_context(
        tracing::info_span!("router.http", otel.kind = "server"),
        headers,
        [
            KeyValue::new("http.request.method", method.to_string()),
            KeyValue::new("url.path", path.to_string()),
            KeyValue::new("http.route", route.to_string()),
        ],
    )
}

/// The root span of a served `SglangService` RPC.
pub fn grpc_span(route: &str, headers: &HeaderMap) -> Span {
    if !exporting() {
        return Span::none();
    }
    let (service, method) = route
        .trim_start_matches('/')
        .rsplit_once('/')
        .expect("an RPC route is `/package.Service/Method`");
    with_inbound_context(
        tracing::info_span!("router.grpc", otel.kind = "server"),
        headers,
        [
            KeyValue::new("rpc.system", "grpc"),
            KeyValue::new("rpc.service", service.to_string()),
            KeyValue::new("rpc.method", method.to_string()),
        ],
    )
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
        span.set_attribute("sgl_router.convert.from", from);
        span.set_attribute("sgl_router.convert.to", to);
    }
    span
}

/// Record a failed stage on its span: the status its error answers with.
pub fn set_stage_error(span: &Span, error: Option<&crate::server::error::ApiError>) {
    if let Some(error) = error {
        set_response_status(
            span,
            "http.response.status_code",
            error.status_code().as_u16(),
        );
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
pub fn set_response_status(span: &Span, attribute: &'static str, status: u16) {
    if !exporting() {
        return;
    }
    span.set_attribute(attribute, i64::from(status));
    if status >= 500 {
        span.set_status(Status::error(format!("http status {status}")));
    }
}

/// The span of one lookup of the prompt's cached prefix in the KV index
/// (`kind` `client`) or in the local radix tree (`internal`).
pub fn prefix_lookup_span(kind: &'static str) -> Span {
    if level() >= 2 {
        tracing::info_span!("router.prefix_lookup", otel.kind = kind)
    } else {
        Span::none()
    }
}

/// What a lookup of the prompt's cached prefix answered, on the lookup's span:
/// the blocks the prompt was split into, the longest prefix any one worker
/// holds, and whether the KV index answered at all.
pub fn set_prefix_lookup(
    span: &Span,
    query_blocks: usize,
    outcome: Result<&PrefixOutcome, &PrefixIndexError>,
) {
    if span.is_none() {
        return;
    }
    span.set_attribute("sgl_router.prefix.query_blocks", query_blocks as i64);
    match outcome {
        Ok(PrefixOutcome::Matched {
            best_prefix_blocks, ..
        }) => span.set_attribute(
            "sgl_router.prefix.matched_blocks",
            i64::from(*best_prefix_blocks),
        ),
        Ok(PrefixOutcome::Empty) => {}
        Err(_) => span.set_status(Status::error("the KV index did not answer")),
    }
}

/// The time from the request's arrival to the first token of its response,
/// as an attribute of the request's root span.
pub fn record_time_to_first_token(span: &Span, request_started_at: Instant) {
    if !exporting() {
        return;
    }
    span.set_attribute(
        "sgl_router.time_to_first_token_ms",
        request_started_at.elapsed().as_millis() as i64,
    );
}

/// How a streamed response ended, as an attribute of the request's root span.
/// Every outcome but `ok` is an error.
pub fn set_stream_outcome(span: &Span, outcome: &'static str) {
    if !exporting() {
        return;
    }
    span.set_attribute("sgl_router.stream.outcome", outcome);
    if outcome != "ok" {
        span.set_status(Status::error(format!("stream {outcome}")));
    }
}

/// The gRPC status the router answered with, as a span attribute.
pub fn set_grpc_status(span: &Span, code: tonic::Code) {
    if !exporting() {
        return;
    }
    span.set_attribute("rpc.grpc.status_code", i64::from(code as i32));
    if code != tonic::Code::Ok {
        span.set_status(Status::error(format!("gRPC status {}", code as i32)));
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
mod tests {
    // The level is process-wide: a test holds the lock until it ends.
    #![allow(clippy::await_holding_lock)]

    use super::*;
    use opentelemetry::propagation::TextMapPropagator;
    use opentelemetry::trace::TracerProvider;
    use opentelemetry::trace::{SpanContext, SpanId, TraceId};
    use opentelemetry_sdk::propagation::TraceContextPropagator;
    use opentelemetry_sdk::trace::{SdkTracerProvider, SpanData, SpanExporter};
    use std::future::Future;
    use std::sync::{Arc, Mutex};
    use tracing::Instrument;
    use tracing_subscriber::layer::SubscriberExt;

    const CALLER_TRACEPARENT: &str = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";

    #[derive(Debug, Clone, Default)]
    struct RecordingExporter(Arc<Mutex<Vec<SpanData>>>);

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
        fn spans(&self) -> Vec<SpanData> {
            self.0.lock().unwrap().clone()
        }
    }

    /// A thread-local subscriber with the OpenTelemetry layer, exporting
    /// to the returned `RecordingExporter`. The returned lock is held for
    /// the test's duration: the trace level is process-wide.
    fn otel_subscriber() -> (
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
        let subscriber = tracing_subscriber::registry()
            .with(tracing_opentelemetry::layer().with_tracer(provider.tracer("test")));
        (
            tracing::subscriber::set_default(subscriber),
            lock,
            provider,
            exporter,
        )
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

    fn attribute<'a>(span: &'a SpanData, key: &str) -> Option<&'a opentelemetry::Value> {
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
            "/v1/chat/completions",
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
        set_response_status(&root, "http.response.status_code", 200);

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
        let root = http_span(&Method::POST, "/generate", "/generate", &HeaderMap::new());
        set_response_status(&root, "http.response.status_code", 503);
        drop(root);
        provider.force_flush().unwrap();
        assert!(matches!(exported.spans()[0].status, Status::Error { .. }));
    }

    /// A stream that did not end well is recorded on the request's span, and
    /// marks it as an error.
    #[test]
    fn a_failed_stream_is_recorded_on_the_request_span() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let root = http_span(&Method::POST, "/generate", "/generate", &HeaderMap::new());
        set_stream_outcome(&root, "ok");
        drop(root);
        let root = http_span(&Method::POST, "/generate", "/generate", &HeaderMap::new());
        set_stream_outcome(&root, "upstream_error");
        drop(root);
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(
            attribute(&spans[0], "sgl_router.stream.outcome"),
            Some(&opentelemetry::Value::from("ok"))
        );
        assert!(matches!(spans[0].status, Status::Unset));
        assert_eq!(
            attribute(&spans[1], "sgl_router.stream.outcome"),
            Some(&opentelemetry::Value::from("upstream_error"))
        );
        assert!(matches!(spans[1].status, Status::Error { .. }));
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
            let root = http_span(&Method::POST, "/generate", "/generate", &HeaderMap::new());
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

    /// `rpc.grpc.status_code` is the gRPC code, and any code but `OK` is an
    /// error.
    #[test]
    fn the_grpc_status_code_is_the_code_of_the_answer() {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let ok = grpc_span("/sglang.api.v1.SglangService/Generate", &HeaderMap::new());
        set_grpc_status(&ok, tonic::Code::Ok);
        let failed = grpc_span("/sglang.api.v1.SglangService/Generate", &HeaderMap::new());
        set_grpc_status(&failed, tonic::Code::Unavailable);
        drop((ok, failed));
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(
            attribute(&spans[0], "rpc.grpc.status_code"),
            Some(&opentelemetry::Value::from(0i64))
        );
        assert!(matches!(spans[0].status, Status::Unset));
        assert_eq!(
            attribute(&spans[1], "rpc.grpc.status_code"),
            Some(&opentelemetry::Value::from(14i64))
        );
        assert_eq!(
            attribute(&spans[1], "rpc.service"),
            Some(&opentelemetry::Value::from("sglang.api.v1.SglangService"))
        );
        assert!(matches!(spans[1].status, Status::Error { .. }));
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
