// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! HTTP proxy — forwards requests to the upstream SGLang worker.

mod abort;
pub mod grpc;
pub mod sse;

pub use abort::AbortOnDrop;

use crate::health::circuit_breaker::CircuitBreaker;
use crate::server::error::ApiError;
use crate::server::header_utils::should_forward_request_header;
use crate::server::metrics::{ClosedConnectionAction, MetricsRegistry};
use crate::workers::WireProtocol;
use anyhow::Context;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Response};
use bytes::Bytes;
use parking_lot::Mutex;
use reqwest::{Client, RequestBuilder, Url};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Parse a worker URL emitted by discovery.  On failure, trip the worker's
/// circuit breaker so the malformed worker drops out of subsequent
/// `healthy_workers_for(...)` selection, then surface the error as
/// `ApiError::WorkerMisconfigured`.
fn parse_worker_url(worker_url: &str, breaker: &CircuitBreaker) -> Result<Url, ApiError> {
    Url::parse(worker_url).map_err(|e| {
        breaker.record_failure();
        ApiError::WorkerMisconfigured {
            worker: worker_url.to_string(),
            source: anyhow::Error::new(e).context("parse worker URL"),
        }
    })
}

/// How an upstream HTTP response status should affect the worker's circuit
/// breaker, at the dispatch sites (`forward_json_to` / `forward_streaming_to`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BreakerOutcome {
    /// The worker was responsive — a 2xx, or a 4xx it answered cleanly (a
    /// client's bad request says nothing about worker health). The non-streaming
    /// arm records success immediately; the streaming arm defers to the pump's
    /// completion hook, which classifies [`sse::StreamEnd::reason`],
    /// since a 2xx head can still be followed
    /// by a body that never completes.
    Success,
    /// A real fault (5xx other than 500 / 503) → `record_failure`: count
    /// toward opening.
    Failure,
    /// The worker answered but declined this request — backpressure (503 / 429)
    /// or a per-request engine exception (500) — or a router-side stream expiry
    /// or abort → `record_backpressure`: never opens the breaker and, while
    /// Closed, leaves an in-progress failure streak intact — but still resolves
    /// a half-open probe so a recovered worker isn't wedged shut.
    Neutral,
}

impl BreakerOutcome {
    fn record(self, breaker: &CircuitBreaker) {
        match self {
            BreakerOutcome::Success => breaker.record_success(),
            BreakerOutcome::Failure => breaker.record_failure(),
            BreakerOutcome::Neutral => breaker.record_backpressure(),
        }
    }
}

/// Classify an upstream status for circuit-breaker accounting.
///
/// A backpressure status — `503 Service Unavailable` or `429 Too Many
/// Requests` — is the worker signalling "responsive but at capacity", not a
/// fault. Counting it as a breaker failure is actively harmful: a saturated
/// worker trips the breaker on its own queue-full 503s, and with a single
/// worker the router then sheds *every* request for the whole cool-down —
/// including after the engine has drained and gone idle. So backpressure is
/// [`Neutral`](BreakerOutcome::Neutral) (see [`CircuitBreaker::record_backpressure`]
/// for its exact effect per breaker state). Other 5xx faults (502 / 504 / …)
/// still count as failures, and transport errors / timeouts / mid-body drops
/// are recorded as failures at the call sites — as are a malformed discovery
/// URL (`parse_worker_url`) and a stream whose body dies after a 2xx head.
///
/// `500 Internal Server Error` is Neutral too: the engine answered, so it is
/// responsive. SGLang returns 500 for an exception raised while handling ONE
/// request (a multimodal processor bug, a template error) and keeps serving
/// everything else. Counting it lets a client replaying one bad request eject
/// a healthy worker for the whole cool-down. A dead engine still trips the
/// breaker through transport errors / timeouts.
///
/// Tradeoff: because 503 / 500 never open the breaker, a worker stuck returning
/// them indefinitely (a wedged engine, not transient load or one bad request)
/// is NOT detected here — HTTP status alone can't distinguish "busy" or "this
/// request failed" from "broken-and-saying-so", and counting them caused the
/// worse fleet-wide false-shed above. Detecting a chronically-failing worker is
/// left to higher-level signals (health checks, readiness probes).
fn breaker_outcome(status: reqwest::StatusCode) -> BreakerOutcome {
    use reqwest::StatusCode;
    match status {
        StatusCode::SERVICE_UNAVAILABLE
        | StatusCode::TOO_MANY_REQUESTS
        | StatusCode::INTERNAL_SERVER_ERROR => BreakerOutcome::Neutral,
        s if s.is_server_error() => BreakerOutcome::Failure,
        _ => BreakerOutcome::Success,
    }
}

/// Router-side expiry or abort says nothing about worker health. Preserve the existing
/// treatment of completed streams and client disconnects; upstream faults,
/// idle timeouts, and pump panics remain failures.
fn stream_breaker_outcome(end: sse::StreamEnd) -> BreakerOutcome {
    use sse::StreamEndReason;
    match end.reason {
        StreamEndReason::Expired | StreamEndReason::Aborted => BreakerOutcome::Neutral,
        StreamEndReason::Completed | StreamEndReason::ClientDisconnect => BreakerOutcome::Success,
        StreamEndReason::UpstreamError
        | StreamEndReason::IdleTimeout
        | StreamEndReason::PumpPanicked => BreakerOutcome::Failure,
    }
}

#[derive(Debug)]
pub struct Proxy {
    /// The negotiating client: HTTP/1.1 in cleartext, and ALPN `h2, http/1.1`
    /// over TLS. Safe against any engine, which is why it is also the client
    /// for side-channel admin traffic (`/flush_cache`).
    default_client: Client,
    /// Cleartext h2c (HTTP/2 prior knowledge). No negotiation happens, so this
    /// is used only for workers whose `/server_info` reported `--enable-http2`
    /// on a cleartext URL.
    h2c_client: Client,
    /// Wall-clock timeout for a non-streaming upstream request, and for a
    /// streaming one's response headers, which SGLang's chat endpoint sends with
    /// the first token. A stream's body is not bounded by it
    /// (long generations are valid), only by the idle and stale-request limits.
    pub request_timeout: Duration,
    /// Maximum silence between streamed upstream chunks; `None` waits forever.
    pub stream_idle_timeout: Option<Duration>,
    /// Whether a plain closed-connection Resend may send the same POST again.
    /// False maps that Resend to Redispatch (`--disable-non-idempotent-retry`).
    pub retry_non_idempotent: bool,
    /// Attached by the app context, which builds the registry after the proxy.
    metrics: Mutex<Option<Arc<MetricsRegistry>>>,
}

/// Build a forwarding client for `protocol`, sharing pool/connect tuning
/// across protocols. The h2c variant pins HTTP/2 prior knowledge, which is
/// what Granian's `HTTPModes.auto` serves on a plaintext port; plaintext has
/// no ALPN, so prior knowledge is the only way to reach it.
fn build_client(protocol: WireProtocol) -> Result<Client, anyhow::Error> {
    let builder = Client::builder()
        .pool_max_idle_per_host(64)
        // Under the engine's SGLANG_TIMEOUT_KEEP_ALIVE, so idle connections close here first.
        .pool_idle_timeout(Duration::from_secs(3))
        .connect_timeout(Duration::from_secs(5));
    // reqwest sets TCP_USER_TIMEOUT to 30 s by default, so a forwarded request is aborted
    // with ETIMEDOUT when the engine reads none of its body for 30 s, e.g. while its HTTP
    // process is busy with a burst of long prompts. request_timeout bounds requests instead.
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    let builder = builder.tcp_user_timeout(None);
    match protocol {
        WireProtocol::Http1 => builder,
        WireProtocol::H2c => builder.http2_prior_knowledge(),
    }
    .build()
    .context("build reqwest client")
}

/// What a forward does when the worker closes its HTTP/1.1 connection before
/// answering. The router cannot tell an idle keep-alive connection closed under
/// an unread request from one reset after the engine took the request in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosedConnection {
    /// Send the same request once more on a new connection. A second copy of a
    /// plain request costs at most duplicate work on the engine.
    Resend,
    /// Fail with `ApiError::UpstreamClosed`, not counted by the breaker: the
    /// caller sends a fresh request to the same worker. A PD leg sent twice as
    /// is registers a second receiver for its bootstrap room on the decode,
    /// which crashes the decode scheduler once prefill's KV arrives.
    Redispatch,
    /// Fail like any other transport error.
    Fail,
}

/// Every error in `e`'s source chain, outermost first.
fn error_chain(e: &dyn std::error::Error) -> String {
    std::iter::successors(Some(e), |c| c.source())
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ")
}

/// A reset, broken pipe or EOF on an open connection, before any response.
fn closed_before_response(e: &reqwest::Error) -> bool {
    use std::io::ErrorKind::{BrokenPipe, ConnectionReset, UnexpectedEof};
    !e.is_connect()
        && std::iter::successors(std::error::Error::source(e), |c| c.source()).any(|c| {
            c.downcast_ref::<hyper::Error>()
                .is_some_and(hyper::Error::is_incomplete_message)
                || c.downcast_ref::<std::io::Error>().is_some_and(|io| {
                    matches!(io.kind(), ConnectionReset | BrokenPipe | UnexpectedEof)
                })
        })
}

impl Proxy {
    /// Build a proxy. `request_timeout` is the per-request wall-clock budget for
    /// non-streaming forwards and for streaming response headers. Connect timeout is hard-coded to 5 s — even a
    /// streaming request fails fast at TCP setup if the worker is unreachable.
    ///
    /// WHY both clients up front: protocol is a per-worker property resolved
    /// from each engine's `/server_info`, so the request path must be able to
    /// pick either one per request. Building them here reduces that to a
    /// selection — no per-request client construction, and no single shared
    /// client whose first writer decides the protocol for the whole fleet.
    pub fn new(request_timeout: Duration) -> Result<Self, anyhow::Error> {
        Ok(Self {
            default_client: build_client(WireProtocol::Http1)?,
            h2c_client: build_client(WireProtocol::H2c)?,
            request_timeout,
            stream_idle_timeout: None,
            retry_non_idempotent: true,
            metrics: Mutex::new(None),
        })
    }

    /// Replay policy for POSTs whose worker connection dies before any
    /// response. Resending is what keeps an idle keep-alive close
    /// transparent, but a worker that read the request and died while
    /// producing is indistinguishable from one that never read it, so the
    /// resend can run the model twice for one request. Operators who prefer
    /// no duplicate inference over keep-alive resilience construct the proxy
    /// with `retry_non_idempotent = false` via
    /// `--disable-non-idempotent-retry` (issue #50132). A caller that already
    /// chose Redispatch or Fail keeps that choice.
    pub fn with_non_idempotent_retry(
        request_timeout: Duration,
        retry_non_idempotent: bool,
    ) -> Result<Self, anyhow::Error> {
        Ok(Self {
            default_client: build_client(WireProtocol::Http1)?,
            h2c_client: build_client(WireProtocol::H2c)?,
            request_timeout,
            stream_idle_timeout: None,
            retry_non_idempotent,
            metrics: Mutex::new(None),
        })
    }

    /// Map a plain Resend to Redispatch when this proxy must not resend a
    /// non-idempotent POST. Redispatch and Fail stay as the caller chose.
    fn closed_connection_policy(&self, on_closed: ClosedConnection) -> ClosedConnection {
        match (self.retry_non_idempotent, on_closed) {
            (false, ClosedConnection::Resend) => ClosedConnection::Redispatch,
            (_, on_closed) => on_closed,
        }
    }

    pub fn with_stream_idle_timeout(mut self, timeout: Duration) -> Self {
        self.stream_idle_timeout = Some(timeout);
        self
    }

    /// Where the proxy's own counters go; without one they are only logged.
    pub fn attach_metrics(&self, metrics: Arc<MetricsRegistry>) {
        *self.metrics.lock() = Some(metrics);
    }

    /// Sends `req` to `worker`. When the worker closes an HTTP/1.1 connection
    /// before answering, `on_closed` says whether to send the same request once
    /// more; not on h2c, where one connection carries many requests.
    async fn send_handling_closed_connection(
        &self,
        req: RequestBuilder,
        worker: &str,
        protocol: WireProtocol,
        on_closed: ClosedConnection,
    ) -> reqwest::Result<reqwest::Response> {
        let retry = match (protocol, on_closed) {
            (WireProtocol::Http1, ClosedConnection::Resend) => req.try_clone(),
            (WireProtocol::Http1, ClosedConnection::Redispatch | ClosedConnection::Fail)
            | (WireProtocol::H2c, _) => None,
        };
        let result = req.send().await;
        let Err(error) = &result else { return result };
        if protocol != WireProtocol::Http1 || !closed_before_response(error) {
            return result;
        }
        let action = match on_closed {
            ClosedConnection::Resend => ClosedConnectionAction::Resent,
            ClosedConnection::Redispatch => ClosedConnectionAction::Redispatched,
            ClosedConnection::Fail => ClosedConnectionAction::Failed,
        };
        tracing::warn!(
            worker = %worker,
            error = %error_chain(error),
            "worker closed the connection before answering; {}",
            match action {
                ClosedConnectionAction::Resent => "resending",
                ClosedConnectionAction::Redispatched => "failing for a fresh dispatch",
                ClosedConnectionAction::Failed => "failing the request",
            },
        );
        if let Some(metrics) = self.metrics.lock().clone() {
            metrics.record_closed_connection(worker, action);
        }
        match retry {
            Some(retry) => retry.send().await,
            None => result,
        }
    }

    /// The forwarding client for `protocol`, taken from the selected worker's
    /// [`crate::workers::Worker::protocol`].
    fn client_for(&self, protocol: WireProtocol) -> &Client {
        match protocol {
            WireProtocol::Http1 => &self.default_client,
            WireProtocol::H2c => &self.h2c_client,
        }
    }

    pub fn abort_on_drop(
        &self,
        worker_url: &str,
        protocol: WireProtocol,
        headers: &HeaderMap,
        rid: Option<&str>,
    ) -> AbortOnDrop {
        Url::parse(worker_url).map_or_else(
            |_| AbortOnDrop::default(),
            |worker| AbortOnDrop::new(self.client_for(protocol), worker_url, &worker, headers, rid),
        )
    }

    /// The client for side-channel admin traffic (e.g. `/flush_cache`), which
    /// fans out across workers and so cannot use any one worker's protocol.
    pub fn admin_client(&self) -> &Client {
        &self.default_client
    }

    /// The error of a failed send. An HTTP/1.1 connection closed before
    /// answering under `Redispatch` is the caller's to resend afresh, so it
    /// does not count against the breaker; every other failure does, on h2c
    /// every failure.
    fn send_error(
        worker: Url,
        e: reqwest::Error,
        path: &str,
        protocol: WireProtocol,
        on_closed: ClosedConnection,
        breaker: &CircuitBreaker,
    ) -> ApiError {
        if protocol == WireProtocol::Http1
            && on_closed == ClosedConnection::Redispatch
            && closed_before_response(&e)
        {
            return ApiError::UpstreamClosed { worker };
        }
        breaker.record_failure();
        Self::classify_reqwest_error_for(worker, e, path)
    }

    /// Classify a reqwest error into the right `ApiError` variant, given an
    /// explicit worker URL. Called from the breaker-gated `forward_*_to`
    /// methods, which carry per-request worker URLs (not a single proxy-level
    /// URL).
    ///
    /// Walks the full source chain to detect timeouts, because reqwest wraps
    /// hyper which wraps `std::io::Error` — a top-level `is_timeout()` check
    /// misses both the wrapped reqwest timeout and the `io::ErrorKind::TimedOut`
    /// cases.
    fn classify_reqwest_error_for(worker: Url, e: reqwest::Error, path: &str) -> ApiError {
        let source = anyhow::Error::new(e).context(format!("worker {worker}: post {path}"));
        let is_timeout = source.chain().any(|c| {
            c.downcast_ref::<reqwest::Error>()
                .is_some_and(|r| r.is_timeout())
        }) || source.chain().any(|c| {
            c.downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::TimedOut)
        });
        if is_timeout {
            ApiError::UpstreamTimeout { worker }
        } else {
            ApiError::UpstreamUnreachable { worker, source }
        }
    }

    /// Breaker-gated JSON POST: acquires a cancellation-safe permit first, classifies the
    /// response status through [`breaker_outcome`] (success / failure /
    /// backpressure), and returns `ApiError::BreakerOpen` immediately when the
    /// breaker is Open.
    ///
    /// `worker_url` is the discovery-emitted worker URL string. It's parsed
    /// to [`reqwest::Url`] internally so we can use [`Url::join`] for clean
    /// path concatenation (no double-slash) and pass a typed URL to the
    /// split error variants (`UpstreamUnreachable` / `UpstreamTimeout` /
    /// `UpstreamStatus`). `on_closed` is applied before any response arrives.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_json_to(
        &self,
        worker_url: &str,
        protocol: WireProtocol,
        on_closed: ClosedConnection,
        breaker: &CircuitBreaker,
        path: &str,
        headers: &HeaderMap,
        body: Bytes,
        abort_rid: Option<&str>,
    ) -> Result<Response<Body>, ApiError> {
        let on_closed = self.closed_connection_policy(on_closed);
        let permit = breaker.acquire().ok_or_else(|| ApiError::BreakerOpen {
            worker: worker_url.to_string(),
        })?;
        let worker = worker_url;
        let worker_url = parse_worker_url(worker, breaker)?;
        let url = worker_url.join(path).map_err(|e| {
            ApiError::Internal(anyhow::Error::new(e).context(format!("join worker path {path}")))
        })?;
        let mut req = self.client_for(protocol).post(url.clone()).body(body);
        req = Self::forwarded_headers(req, headers);
        req = req
            .header("content-type", "application/json")
            .timeout(self.request_timeout);
        let mut abort = AbortOnDrop::new(
            self.client_for(protocol),
            worker,
            &worker_url,
            headers,
            abort_rid,
        );
        let resp = self
            .send_handling_closed_connection(req, worker, protocol, on_closed)
            .await
            .map_err(|e| {
                Self::send_error(worker_url.clone(), e, path, protocol, on_closed, breaker)
            })?;
        let status = resp.status();
        // Defer breaker recording until after the body completes — a
        // worker that returns 2xx headers and then drops mid-body is
        // still failing the request, and crediting it as healthy lets
        // a misbehaving worker stay eligible. For 5xx the early bail is
        // safe (no body to consume meaningfully), but we still wait
        // until after the read attempt to record exactly once.
        let bytes = match resp.bytes().await {
            Ok(b) => b,
            Err(e) => {
                // Walk the full source chain (`{:#}`) like the connect-error
                // handler in `classify_reqwest_error_for` — a mid-body drop's
                // real cause (incomplete message, connection reset) lives in the
                // wrapped source, not the outer reqwest error.
                let cause = anyhow::Error::new(e);
                tracing::warn!(
                    upstream = %url,
                    status = %status,
                    error = %format_args!("{cause:#}"),
                    "upstream dropped connection mid-body",
                );
                breaker.record_failure();
                return Err(ApiError::UpstreamStatus { status });
            }
        };
        abort.disarm();
        match breaker_outcome(status) {
            BreakerOutcome::Failure => breaker.record_failure(),
            BreakerOutcome::Success => breaker.record_success(),
            // Backpressure (503/429): the engine is healthy but busy. This never
            // opens the breaker and (in Closed) leaves the failure streak
            // intact, but it DOES resolve a half-open probe so a recovered
            // worker that answers a probe with 503 isn't wedged shut.
            BreakerOutcome::Neutral => breaker.record_backpressure(),
        }
        permit.disarm();
        let mut out = Response::new(Body::from(bytes));
        *out.status_mut() = status;
        out.headers_mut().insert(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("application/json"),
        );
        Ok(out)
    }

    /// `req` with the caller's allow-listed headers, under the trace context of
    /// the span the request is sent in.
    fn forwarded_headers(mut req: RequestBuilder, headers: &HeaderMap) -> RequestBuilder {
        // With tracing off there is no context to inject: keep the direct,
        // allocation-free pass the router always had.
        if !crate::server::spans::exporting() {
            for (name, value) in headers {
                if should_forward_request_header(name) {
                    req = req.header(name, value);
                }
            }
            return req;
        }
        let mut forwarded = HeaderMap::new();
        for (name, value) in headers {
            if should_forward_request_header(name) {
                forwarded.append(name, value.clone());
            }
        }
        crate::server::spans::inject_trace_context(&mut forwarded);
        for (name, value) in &forwarded {
            req = req.header(name, value);
        }
        req
    }

    /// Breaker-gated streaming POST: acquires a cancellation-safe permit first, classifies
    /// the response status through [`breaker_outcome`], and returns
    /// `ApiError::BreakerOpen` when Open.
    ///
    /// `stream_guards` — when `Some`, the value is threaded into the SSE
    /// pump task and held for the entire body lifetime (headers → last byte
    /// / client disconnect).  The proxy does not inspect the boxed value; it
    /// relies entirely on `Drop` semantics, so callers typically pack
    /// `(LoadGuard, RouterInflightLoadGuard)` here. This keeps both the per-worker
    /// `active_requests` counter and the per-request active-load entry alive
    /// for the full streaming lifetime — without which a long-running SSE
    /// response would under-report load.
    // Each parameter is a distinct, required input to a single upstream
    // forward (target, protocol, breaker, path, headers, body, plus the
    // streaming-lifetime callbacks). Bundling them into a struct purely to
    // satisfy the arg-count heuristic would add indirection without clarity.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_streaming_to(
        &self,
        worker_url: &str,
        protocol: WireProtocol,
        on_closed: ClosedConnection,
        breaker: &Arc<CircuitBreaker>,
        path: &str,
        headers: &HeaderMap,
        body: Bytes,
        abort_rid: Option<&str>,
        stream_guards: Option<Box<dyn Send + 'static>>,
        on_first_byte: Option<Box<dyn FnOnce() + Send + 'static>>,
        on_stream_end: Option<Box<dyn FnOnce(sse::StreamEnd) + Send + 'static>>,
        expiration: Option<CancellationToken>,
        stream_abort: Option<CancellationToken>,
    ) -> Result<Response<Body>, ApiError> {
        let on_closed = self.closed_connection_policy(on_closed);
        let permit = breaker.acquire().ok_or_else(|| ApiError::BreakerOpen {
            worker: worker_url.to_string(),
        })?;
        let worker = worker_url;
        let worker_url = parse_worker_url(worker, breaker)?;
        let url = worker_url.join(path).map_err(|e| {
            ApiError::Internal(anyhow::Error::new(e).context(format!("join worker path {path}")))
        })?;
        let mut req = self.client_for(protocol).post(url.clone()).body(body);
        req = Self::forwarded_headers(req, headers);
        req = req
            .header("content-type", "application/json")
            .header("accept", "text/event-stream");
        let mut abort = AbortOnDrop::new(
            self.client_for(protocol),
            worker,
            &worker_url,
            headers,
            abort_rid,
        );
        // A worker that never answers is a fault, unlike a long stream once it answers.
        let resp = match tokio::time::timeout(
            self.request_timeout,
            self.send_handling_closed_connection(req, worker, protocol, on_closed),
        )
        .await
        {
            Ok(Ok(resp)) => resp,
            Ok(Err(e)) => {
                return Err(Self::send_error(
                    worker_url, e, path, protocol, on_closed, breaker,
                ));
            }
            Err(_) => {
                breaker.record_failure();
                return Err(ApiError::UpstreamTimeout { worker: worker_url });
            }
        };
        let status = resp.status();
        if !status.is_success() {
            abort.disarm();
        }
        let upstream_ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string();
        // SGLang's `text/event-stream; charset=utf-8`: clients that decode by the
        // header would otherwise read the UTF-8 events as Latin-1.
        let content_type = if status.is_success() {
            "text/event-stream; charset=utf-8".to_string()
        } else {
            upstream_ct
        };
        // Breaker recording is deferred to the pump's completion hook so
        // an upstream that returns 2xx headers and then drops mid-stream
        // is recorded as a failure. For a genuine 5xx fault we record_failure
        // up front and skip the pump hook (the body we surface is the
        // error response — its stream completing is not a worker win). For a
        // backpressure status (503/429) we record_backpressure up front and
        // skip the hook: a busy-but-healthy engine's queue-full responses can't
        // open the breaker, but a half-open probe answered with 503 is still
        // resolved rather than wedged (see `breaker_outcome` /
        // `record_backpressure`).
        let caller_end_hook = if status.is_success() {
            on_stream_end
        } else {
            None
        };
        let on_complete: Option<Box<dyn FnOnce(sse::StreamEnd) + Send + 'static>> =
            match breaker_outcome(status) {
                BreakerOutcome::Failure => {
                    breaker.record_failure();
                    None
                }
                BreakerOutcome::Neutral => {
                    breaker.record_backpressure();
                    None
                }
                BreakerOutcome::Success => {
                    let breaker_for_hook = Arc::clone(breaker);
                    Some(Box::new(move |end| {
                        if end.reason == sse::StreamEndReason::Completed {
                            abort.disarm();
                        }
                        match stream_breaker_outcome(end) {
                            BreakerOutcome::Success => breaker_for_hook.record_success(),
                            BreakerOutcome::Failure => breaker_for_hook.record_failure(),
                            BreakerOutcome::Neutral => breaker_for_hook.record_backpressure(),
                        }
                        if let Some(hook) = caller_end_hook {
                            hook(end);
                        }
                    }))
                }
            };
        // Only record TTFT for successful streams; error-body chunks are not
        // generated tokens.
        let first_byte_hook = if status.is_success() {
            on_first_byte
        } else {
            None
        };
        permit.disarm();
        let body = sse::bytes_stream_to_body(
            resp.bytes_stream(),
            stream_guards,
            on_complete,
            first_byte_hook,
            sse::StreamLimits {
                idle_timeout: self.stream_idle_timeout,
                expiration,
                abort: stream_abort.filter(|_| status.is_success()),
            },
        );
        let mut out = Response::new(body);
        *out.status_mut() = status;
        out.headers_mut().insert(
            HeaderName::from_static("content-type"),
            HeaderValue::from_str(&content_type)
                .unwrap_or_else(|_| HeaderValue::from_static("application/json")),
        );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::health::circuit_breaker::CircuitBreakerConfig;
    use axum::routing::post;
    use axum::Router;
    use reqwest::StatusCode;
    use std::num::NonZeroU32;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;

    #[tokio::test]
    async fn new_returns_result_not_panic() {
        let p = Proxy::new(Duration::from_secs(5)).unwrap();
        assert_eq!(p.request_timeout, Duration::from_secs(5));
    }

    /// `client_for` routes each protocol to its own field, and admin traffic
    /// shares the default client. Asserting the two clients differ by address
    /// would be vacuous — they are distinct struct fields, so that holds even
    /// if `build_client` ignored its argument. What the selector must get right
    /// is the mapping, so pin that instead; the on-the-wire difference between
    /// the two clients is covered by tests/proxy/h2c_forward.rs.
    #[tokio::test]
    async fn client_for_maps_each_protocol_to_its_own_client() {
        let p = Proxy::new(Duration::from_secs(5)).unwrap();
        assert!(std::ptr::eq(
            p.client_for(WireProtocol::Http1),
            &p.default_client
        ));
        assert!(std::ptr::eq(p.client_for(WireProtocol::H2c), &p.h2c_client));
        assert!(std::ptr::eq(
            p.client_for(WireProtocol::Http1),
            p.admin_client()
        ));
    }

    #[tokio::test]
    async fn cancelled_forwards_release_half_open_probes() {
        use futures::FutureExt;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let proxy = Proxy::new(Duration::from_secs(60)).unwrap();
        let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
            threshold: NonZeroU32::new(1).unwrap(),
            cool_down: Duration::ZERO,
        }));
        breaker.record_failure();
        let headers = HeaderMap::new();
        assert!(proxy
            .forward_json_to(
                &url,
                WireProtocol::Http1,
                ClosedConnection::Resend,
                &breaker,
                "/chat",
                &headers,
                Bytes::new(),
                None,
            )
            .now_or_never()
            .is_none());
        assert!(breaker.would_allow());
        assert!(proxy
            .forward_streaming_to(
                &url,
                WireProtocol::Http1,
                ClosedConnection::Resend,
                &breaker,
                "/chat",
                &headers,
                Bytes::new(),
                None,
                None,
                None,
                None,
                None,
                None,
            )
            .now_or_never()
            .is_none());
        assert!(breaker.would_allow());
    }

    #[test]
    fn breaker_outcome_treats_backpressure_as_neutral() {
        // Backpressure: healthy but busy — must not touch the breaker.
        assert_eq!(
            breaker_outcome(StatusCode::SERVICE_UNAVAILABLE),
            BreakerOutcome::Neutral,
        );
        assert_eq!(
            breaker_outcome(StatusCode::TOO_MANY_REQUESTS),
            BreakerOutcome::Neutral,
        );
        // A per-request engine exception: responsive, not a worker fault.
        assert_eq!(
            breaker_outcome(StatusCode::INTERNAL_SERVER_ERROR),
            BreakerOutcome::Neutral,
        );
        // Genuine faults: still failures.
        for s in [StatusCode::BAD_GATEWAY, StatusCode::GATEWAY_TIMEOUT] {
            assert_eq!(breaker_outcome(s), BreakerOutcome::Failure, "{s}");
        }
        // Non-5xx (incl. 4xx client errors): treated as success.
        for s in [
            StatusCode::OK,
            StatusCode::BAD_REQUEST,
            StatusCode::NOT_FOUND,
        ] {
            assert_eq!(breaker_outcome(s), BreakerOutcome::Success, "{s}");
        }
    }

    /// A fake upstream that answers every POST with a fixed status + tiny body.
    async fn spawn_status_worker(status: u16) -> (String, oneshot::Sender<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let code = StatusCode::from_u16(status).unwrap();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || async move { (code, "{\"error\":\"x\"}") }),
        );
        let (tx, rx) = oneshot::channel::<()>();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });
        (format!("http://127.0.0.1:{port}"), tx)
    }

    async fn spawn_pending_stream_worker() -> (String, oneshot::Sender<()>) {
        use futures::StreamExt;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Body::from_stream(
                    futures::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(
                        b"data: chunk\n\n",
                    ))])
                    .chain(futures::stream::pending()),
                )
            }),
        );
        let (tx, rx) = oneshot::channel();
        tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await
                .unwrap();
        });
        (format!("http://{address}"), tx)
    }

    async fn pending_stream_body(
        proxy: &Proxy,
        url: &str,
        breaker: &Arc<CircuitBreaker>,
        expiration: Option<CancellationToken>,
    ) -> Body {
        use http_body_util::BodyExt;

        let response = proxy
            .forward_streaming_to(
                url,
                WireProtocol::Http1,
                ClosedConnection::Resend,
                breaker,
                "/v1/chat/completions",
                &HeaderMap::new(),
                Bytes::from_static(b"{}"),
                None,
                None,
                None,
                None,
                expiration,
                None,
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        tokio::time::timeout(Duration::from_secs(2), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        body
    }

    #[tokio::test]
    async fn stream_expiry_preserves_breaker_failure_streak() {
        use http_body_util::BodyExt;

        let (url, _shutdown) = spawn_pending_stream_worker().await;
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let breaker = Arc::new(CircuitBreaker::new());
        breaker.record_failure();
        breaker.record_failure();
        for _ in 0..6 {
            let expiration = CancellationToken::new();
            let body = pending_stream_body(&proxy, &url, &breaker, Some(expiration.clone())).await;
            expiration.cancel();
            let error = tokio::time::timeout(Duration::from_secs(2), body.collect())
                .await
                .unwrap()
                .unwrap_err();
            assert!(error.to_string().contains("stale_request_timeout"));
            assert_eq!(
                breaker.snapshot().state_code,
                0,
                "expiry must not add a failure"
            );
        }
        breaker.record_failure();
        assert_eq!(
            breaker.snapshot().state_code,
            1,
            "expiry must not reset prior failures"
        );
    }

    #[tokio::test]
    async fn stream_expiry_resolves_half_open_probe() {
        use http_body_util::BodyExt;

        let (url, _shutdown) = spawn_pending_stream_worker().await;
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
            threshold: NonZeroU32::new(1).unwrap(),
            cool_down: Duration::ZERO,
        }));
        breaker.record_failure();
        let expiration = CancellationToken::new();
        let body = pending_stream_body(&proxy, &url, &breaker, Some(expiration.clone())).await;
        assert_eq!(breaker.snapshot().state_code, 2);
        assert!(!breaker.would_allow());
        expiration.cancel();
        let error = tokio::time::timeout(Duration::from_secs(2), body.collect())
            .await
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("stale_request_timeout"));
        assert_eq!(breaker.snapshot().state_code, 0);
        assert!(breaker.would_allow());
    }

    #[tokio::test]
    async fn stream_idle_timeout_still_trips_breaker() {
        use http_body_util::BodyExt;

        let (url, _shutdown) = spawn_pending_stream_worker().await;
        let mut proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        proxy.stream_idle_timeout = Some(Duration::from_millis(20));
        let breaker = Arc::new(CircuitBreaker::with_config(CircuitBreakerConfig {
            threshold: NonZeroU32::new(1).unwrap(),
            cool_down: Duration::from_secs(30),
        }));
        let body = pending_stream_body(&proxy, &url, &breaker, None).await;
        let error = tokio::time::timeout(Duration::from_secs(2), body.collect())
            .await
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("idle timeout"));
        assert_eq!(breaker.snapshot().state_code, 1);
        assert!(!breaker.would_allow());
    }

    /// A saturated engine's own queue-full 503s must not trip the router's
    /// circuit breaker. Dispatch far past any plausible failure threshold and
    /// assert the breaker stays Closed and admitting.
    #[tokio::test]
    async fn engine_503_does_not_trip_breaker() {
        let (url, _shutdown) = spawn_status_worker(503).await;
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let breaker = CircuitBreaker::new();
        let headers = HeaderMap::new();

        for i in 0..50 {
            let resp = proxy
                .forward_json_to(
                    &url,
                    WireProtocol::Http1,
                    ClosedConnection::Resend,
                    &breaker,
                    "/v1/chat/completions",
                    &headers,
                    Bytes::from_static(b"{}"),
                    None,
                )
                .await
                .expect("dispatch should reach the worker (breaker must stay closed)");
            assert_eq!(
                resp.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "iter {i}: client must still see the engine's 503",
            );
            assert_eq!(
                breaker.snapshot().state_code,
                0,
                "iter {i}: 503 backpressure must leave the breaker Closed",
            );
        }
        assert!(
            breaker.would_allow(),
            "breaker must keep admitting after a burst of engine 503s",
        );
    }

    /// An engine answering 500 for a request it can't process (a per-request
    /// processor exception) is still healthy: replaying that request past the
    /// threshold must leave the breaker Closed, and the client still sees 500.
    #[tokio::test]
    async fn engine_500_does_not_trip_breaker() {
        let (url, _shutdown) = spawn_status_worker(500).await;
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let breaker = CircuitBreaker::new();
        let headers = HeaderMap::new();

        for i in 0..6 {
            let resp = proxy
                .forward_json_to(
                    &url,
                    WireProtocol::Http1,
                    ClosedConnection::Resend,
                    &breaker,
                    "/v1/chat/completions",
                    &headers,
                    Bytes::from_static(b"{}"),
                    None,
                )
                .await
                .expect("dispatch must reach the worker (breaker stays closed)");
            assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR, "iter {i}");
        }
        assert_eq!(
            breaker.snapshot().state_code,
            0,
            "per-request 500s must leave the breaker Closed",
        );
    }

    /// Contrast guard, so the 503 / 500 carve-outs cannot disable fault
    /// detection: a genuine 5xx fault (502) MUST still open the breaker. Loops
    /// on `would_allow()` rather than a fixed count so the test stays correct if
    /// the default `CircuitBreakerConfig` threshold changes.
    #[tokio::test]
    async fn engine_502_still_trips_breaker() {
        let (url, _shutdown) = spawn_status_worker(502).await;
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let breaker = CircuitBreaker::new();
        let headers = HeaderMap::new();

        for _ in 0..50 {
            if !breaker.would_allow() {
                break;
            }
            let _ = proxy
                .forward_json_to(
                    &url,
                    WireProtocol::Http1,
                    ClosedConnection::Resend,
                    &breaker,
                    "/v1/chat/completions",
                    &headers,
                    Bytes::from_static(b"{}"),
                    None,
                )
                .await;
        }
        assert_eq!(
            breaker.snapshot().state_code,
            1,
            "a run of 502s must open the breaker (fault detection still works)",
        );
    }

    /// End-to-end wedge guard: a breaker that opened on real faults, then has
    /// its half-open probe answered with a 503, must RECOVER — not stay shut
    /// out forever. Exercises the `Neutral => record_backpressure` wiring in
    /// `forward_json_to` through the half-open path.
    #[tokio::test]
    async fn engine_503_recovers_a_half_open_breaker() {
        let (url, _shutdown) = spawn_status_worker(503).await;
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        // threshold=1 so one prior fault opens it; a short cooldown so the probe
        // is admitted quickly. The wait below is an order of magnitude longer
        // than the cooldown rather than a thin margin, since this test needs a
        // real socket and so cannot pause the clock.
        let breaker = CircuitBreaker::with_config(CircuitBreakerConfig {
            threshold: NonZeroU32::new(1).unwrap(),
            cool_down: Duration::from_millis(20),
        });
        let headers = HeaderMap::new();

        // Simulate a prior genuine fault (e.g. a 500 / timeout) that tripped it.
        breaker.record_failure();
        assert_eq!(breaker.snapshot().state_code, 1, "breaker should be Open");

        // Let the cooldown elapse so the next dispatch claims the half-open probe.
        tokio::time::sleep(Duration::from_millis(200)).await;

        let resp = proxy
            .forward_json_to(
                &url,
                WireProtocol::Http1,
                ClosedConnection::Resend,
                &breaker,
                "/v1/chat/completions",
                &headers,
                Bytes::from_static(b"{}"),
                None,
            )
            .await
            .expect("the half-open probe must be admitted and reach the worker");
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            breaker.snapshot().state_code,
            0,
            "a 503 answer to the probe must close the breaker, not wedge it half-open",
        );
        assert!(
            breaker.would_allow(),
            "worker must admit traffic again after recovering from the probe",
        );
    }

    /// Streaming path parity: the engine's 503 on the streaming arm must also
    /// leave the breaker untouched (no up-front failure, no completion hook).
    #[tokio::test]
    async fn engine_503_does_not_trip_breaker_streaming() {
        use http_body_util::BodyExt;

        let (url, _shutdown) = spawn_status_worker(503).await;
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let breaker = Arc::new(CircuitBreaker::new());
        let headers = HeaderMap::new();

        for i in 0..6 {
            let resp = proxy
                .forward_streaming_to(
                    &url,
                    WireProtocol::Http1,
                    ClosedConnection::Resend,
                    &breaker,
                    "/v1/chat/completions",
                    &headers,
                    Bytes::from_static(b"{}"),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .expect("streaming dispatch should reach the worker");
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "iter {i}");
            // Drain the body so the pump task runs to completion (would fire any
            // completion hook). For a 503 there is none, but draining proves it.
            let _ = resp.into_body().collect().await;
            assert_eq!(
                breaker.snapshot().state_code,
                0,
                "iter {i}: streaming 503 must leave the breaker Closed",
            );
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum Failure {
        /// Close with the request unread, so the kernel resets the connection.
        Reset,
        /// Read the request, then close.
        Close,
        /// Read the request and never answer.
        Hang,
    }

    /// A raw HTTP/1.1 worker failing its first `failing` connections; also
    /// returns how many connections it accepted.
    async fn spawn_failing_worker(failing: usize, failure: Failure) -> (String, Arc<AtomicUsize>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let accepted = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&accepted);
        tokio::spawn(async move {
            let mut hung = Vec::new();
            while let Ok((mut socket, _)) = listener.accept().await {
                let fail = count.fetch_add(1, Ordering::SeqCst) < failing;
                if fail && matches!(failure, Failure::Reset) {
                    let _ = socket.peek(&mut [0]).await;
                    continue;
                }
                let mut head = Vec::new();
                let mut buf = [0; 1024];
                while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                    match socket.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => head.extend_from_slice(&buf[..n]),
                    }
                }
                if !fail {
                    let _ = socket
                        .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
                        .await;
                } else if matches!(failure, Failure::Hang) {
                    hung.push(socket);
                }
            }
        });
        (url, accepted)
    }

    /// A closed connection is resent once on the same worker, fails without
    /// touching the breaker for the caller to dispatch afresh, or fails like
    /// any transport error; a timeout is never resent. Each closed connection
    /// is counted with what was done.
    #[tokio::test]
    async fn closed_connection_is_resent_redispatched_or_failed() {
        use ClosedConnection::{Fail, Redispatch, Resend};
        for (failing, failure, on_closed, status, connections) in [
            (1, Failure::Reset, Resend, StatusCode::OK, 2),
            (1, Failure::Close, Resend, StatusCode::OK, 2),
            (
                usize::MAX,
                Failure::Close,
                Resend,
                StatusCode::BAD_GATEWAY,
                2,
            ),
            (1, Failure::Hang, Resend, StatusCode::GATEWAY_TIMEOUT, 1),
            (1, Failure::Reset, Redispatch, StatusCode::BAD_GATEWAY, 1),
            (1, Failure::Close, Redispatch, StatusCode::BAD_GATEWAY, 1),
            (1, Failure::Hang, Redispatch, StatusCode::GATEWAY_TIMEOUT, 1),
            (1, Failure::Reset, Fail, StatusCode::BAD_GATEWAY, 1),
            (1, Failure::Close, Fail, StatusCode::BAD_GATEWAY, 1),
            (1, Failure::Hang, Fail, StatusCode::GATEWAY_TIMEOUT, 1),
        ] {
            let (url, accepted) = spawn_failing_worker(failing, failure).await;
            let proxy = Proxy::new(Duration::from_millis(500)).unwrap();
            let metrics = MetricsRegistry::new();
            proxy.attach_metrics(Arc::clone(&metrics));
            // One failure opens the breaker, so its state says whether one was recorded.
            let breaker = CircuitBreaker::with_config(CircuitBreakerConfig {
                threshold: NonZeroU32::new(1).unwrap(),
                cool_down: Duration::from_secs(60),
            });
            let result = proxy
                .forward_json_to(
                    &url,
                    WireProtocol::Http1,
                    on_closed,
                    &breaker,
                    "/generate",
                    &HeaderMap::new(),
                    Bytes::new(),
                    None,
                )
                .await;
            let case = format!("{failure:?} {on_closed:?}");
            let closed = matches!(result, Err(ApiError::UpstreamClosed { .. }));
            let got = result.map_or_else(|e| e.status_code(), |r| r.status());
            let conns = accepted.load(Ordering::SeqCst);
            assert_eq!((got, conns), (status, connections), "{case}");
            let hung = matches!(failure, Failure::Hang);
            assert_eq!(closed, on_closed == Redispatch && !hung, "{case}");
            assert_eq!(breaker.would_allow(), got.is_success() || closed, "{case}");
            let action = match on_closed {
                Resend => "resent",
                Redispatch => "redispatched",
                Fail => "failed",
            };
            let counted = format!(
                "sgl_router_worker_closed_connections_total{{worker_url=\"{url}\",action=\"{action}\"}} 1"
            );
            assert_eq!(metrics.render().contains(&counted), !hung, "{case}");
        }
    }

    /// On h2c one connection carries many requests, so a closed one is an
    /// ordinary failure under every policy: breaker-counted and never resent.
    #[tokio::test]
    async fn h2c_closed_connection_is_an_ordinary_failure() {
        use ClosedConnection::{Fail, Redispatch, Resend};
        for on_closed in [Resend, Redispatch, Fail] {
            let (url, accepted) = spawn_failing_worker(usize::MAX, Failure::Close).await;
            let proxy = Proxy::new(Duration::from_millis(500)).unwrap();
            let metrics = MetricsRegistry::new();
            proxy.attach_metrics(Arc::clone(&metrics));
            let breaker = CircuitBreaker::with_config(CircuitBreakerConfig {
                threshold: NonZeroU32::new(1).unwrap(),
                cool_down: Duration::from_secs(60),
            });
            let result = proxy
                .forward_json_to(
                    &url,
                    WireProtocol::H2c,
                    on_closed,
                    &breaker,
                    "/generate",
                    &HeaderMap::new(),
                    Bytes::new(),
                    None,
                )
                .await;
            let case = format!("{on_closed:?}: {result:?}");
            assert!(
                matches!(result, Err(ApiError::UpstreamUnreachable { .. })),
                "{case}"
            );
            assert_eq!(accepted.load(Ordering::SeqCst), 1, "{case}");
            assert!(!breaker.would_allow(), "{case}");
            assert!(
                !metrics
                    .render()
                    .contains("sgl_router_worker_closed_connections_total{worker_url"),
                "{case}"
            );
        }
    }

    /// `--disable-non-idempotent-retry` maps a plain Resend to Redispatch:
    /// one connection, UpstreamClosed, breaker untouched. Redispatch and Fail
    /// keep the caller's choice.
    #[tokio::test]
    async fn disable_non_idempotent_retry_redispatches_a_plain_resend() {
        use ClosedConnection::{Fail, Redispatch, Resend};
        for (on_closed, expect_closed, connections) in [
            (Resend, true, 1),
            (Redispatch, true, 1),
            (Fail, false, 1),
        ] {
            let (url, accepted) = spawn_failing_worker(usize::MAX, Failure::Close).await;
            let proxy =
                Proxy::with_non_idempotent_retry(Duration::from_millis(500), false).unwrap();
            let breaker = CircuitBreaker::with_config(CircuitBreakerConfig {
                threshold: NonZeroU32::new(1).unwrap(),
                cool_down: Duration::from_secs(60),
            });
            let result = proxy
                .forward_json_to(
                    &url,
                    WireProtocol::Http1,
                    on_closed,
                    &breaker,
                    "/generate",
                    &HeaderMap::new(),
                    Bytes::new(),
                    None,
                )
                .await;
            let case = format!("{on_closed:?}: {result:?}");
            let closed = matches!(result, Err(ApiError::UpstreamClosed { .. }));
            assert_eq!(closed, expect_closed, "{case}");
            assert_eq!(accepted.load(Ordering::SeqCst), connections, "{case}");
            assert_eq!(breaker.would_allow(), closed, "{case}");
        }
    }
}
