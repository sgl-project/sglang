// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Plain and PD forwarding, including load tracking and streaming metrics.

use super::nonempty_header;
use super::preparation::{
    append_fields, generate_room_id, generate_room_id_for_rank, BootstrapFields, PreparedRequest,
};
use crate::config::DpRankPolicy;
use crate::discovery::{ModelId, WorkerId, WorkerMode};
use crate::policies::dp_rank::{expected_rank_tokens, select_dp_rank};
use crate::proxy::grpc::{Additions, GrpcResponse};
use crate::proxy::sse::{self, ErrorEventScanner, PumpItem, StreamEnd, StreamEndReason};
use crate::proxy::Proxy;
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::server::metrics::{
    classify_stream_end, outcome_from_status, MediaCounts, MetricsRegistry, RequestLogContext,
    RequestOutcome, StaleRequestOutcome, WorkerModeLabel,
};
use crate::state::kv_events::prefix_provider::RankDepths;
use crate::state::load_monitor::router_inflight_load::RouterInflightLoadGuard;
use crate::workers::{DecodeSlot, DpRankGuard, LoadGuard, Worker};
use axum::body::Body;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Response, StatusCode};
use axum::response::IntoResponse;
use bytes::Bytes;
use futures::StreamExt;
use sglang_api_types::api::v1::GenerateRequest;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

// Expose the selected decode worker to both PD workers and the client.
const X_SGL_DECODE_URL: HeaderName = HeaderName::from_static("x-sgl-decode-url");
// SGLang's DP controller dispatches to this rank; it outranks `routed_dp_rank` in the body.
const X_DATA_PARALLEL_RANK: HeaderName = HeaderName::from_static("x-data-parallel-rank");
type LoadGuards = (LoadGuard, RouterInflightLoadGuard, Option<DpRankGuard>);

/// A plain worker, or a prefill worker paired with a decode worker for PD.
pub(super) struct SelectedWorkers {
    pub(super) prefill: Arc<Worker>,
    pub(super) decode: Option<Arc<Worker>>,
    pub(super) track_dispatch_timestamps: bool,
}

/// PD sends to both workers and returns the decode response.
/// One dispatch attempt's client-ready response.
pub(super) struct HttpDispatched {
    pub(super) response: Response<Body>,
    /// The workers to avoid on a retry, set only when nothing beyond a
    /// failure status reached the client, so another worker may serve it.
    pub(super) retry_excluding: Vec<WorkerId>,
}

pub(super) async fn forward_request(
    ctx: &AppContext,
    request: &mut PreparedRequest,
    workers: SelectedWorkers,
    headers: HeaderMap,
    request_started_at: Instant,
    duration: &Arc<RequestDurationGuard>,
) -> Result<HttpDispatched, ApiError> {
    let dispatched = dispatch(
        Http,
        ctx,
        request,
        workers,
        headers,
        request_started_at,
        duration,
    )
    .await?;
    let mut response = match dispatched.result {
        Ok(mut response) => {
            if let Some(hint) = dispatched.decode_url_header {
                response.headers_mut().insert(X_SGL_DECODE_URL, hint);
            }
            response
        }
        Err(error) => error.into_response(),
    };
    response.extensions_mut().insert(dispatched.log_context);
    Ok(HttpDispatched {
        response,
        retry_excluding: dispatched.retry_excluding,
    })
}

/// [`forward_request`] for a gRPC client: the engines are called with `rpc`.
/// The log context is `None` when the request failed before dispatch.
pub(super) async fn forward_request_grpc(
    rpc: GenerateRequest,
    ctx: &AppContext,
    request: &mut PreparedRequest,
    routing: &super::ModelRouting<'_>,
    headers: HeaderMap,
    request_started_at: Instant,
) -> (Result<GrpcResponse, ApiError>, Option<RequestLogContext>) {
    let transport = Grpc(Arc::new(rpc));
    let mut excluded = Vec::new();
    let mut failed = None;
    let mut duration = None;
    for attempt in 0..ctx.config.proxy.max_attempts.get() {
        if attempt > 0 {
            let deadline = ctx.router_inflight_load.stale_request_timeout();
            let Some(remaining) = deadline.checked_sub(request_started_at.elapsed()) else {
                break;
            };
            tokio::time::sleep(ctx.config.proxy.backoff(attempt).min(remaining)).await;
            if request_started_at.elapsed() >= deadline {
                break;
            }
        }
        let workers = match routing
            .select_workers(ctx, request, &headers, &excluded)
            .await
        {
            Ok(workers) => workers,
            Err(error) => return failed.unwrap_or((Err(error), None)),
        };
        if failed.is_some() {
            ctx.metrics.record_retry(&request.model.0);
        }
        let duration = duration.get_or_insert_with(|| {
            RequestDurationGuard::new(ctx, &request.model, request_started_at)
        });
        let dispatched = match dispatch(
            transport.clone(),
            ctx,
            request,
            workers,
            headers.clone(),
            request_started_at,
            duration,
        )
        .await
        {
            Ok(dispatched) => dispatched,
            Err(error) => return (Err(error), None),
        };
        let result = (dispatched.result, Some(dispatched.log_context));
        if dispatched.retry_excluding.is_empty() {
            return result;
        }
        excluded.extend(dispatched.retry_excluding);
        failed = Some(result);
    }
    failed.expect("at least one attempt")
}

struct Dispatched<R> {
    result: Result<R, ApiError>,
    log_context: RequestLogContext,
    decode_url_header: Option<HeaderValue>,
    retry_excluding: Vec<WorkerId>,
}

async fn dispatch<T: Transport>(
    transport: T,
    ctx: &AppContext,
    request: &mut PreparedRequest,
    workers: SelectedWorkers,
    mut headers: HeaderMap,
    request_started_at: Instant,
    duration: &Arc<RequestDurationGuard>,
) -> Result<Dispatched<T::Response>, ApiError> {
    let SelectedWorkers {
        prefill,
        decode,
        track_dispatch_timestamps,
    } = workers;
    let decode = decode.filter(|_| !prefill_answers_alone(ctx, request, &prefill));
    let decode_url_header = decode
        .as_ref()
        .and_then(|worker| parse_decode_url_header(&worker.url));
    if let Some(hint) = &decode_url_header {
        headers.insert(X_SGL_DECODE_URL, hint.clone());
    }
    // Only the router chooses DP ranks; a client-supplied rank is never forwarded.
    headers.remove(X_DATA_PARALLEL_RANK);
    let dp_aware = ctx.config.model.dp_aware && request.accepts_dp_rank();
    // The engine gives fan-out item i the room `room + i`, so in PD decode looks
    // for each item on a different prefill rank; one pinned rank would break that.
    let unpin_prefill = dp_aware && decode.is_some() && request.fans_out;
    let prefill_rank = (dp_aware && !unpin_prefill)
        .then(|| prompt_dp_rank(ctx, request, &headers, &prefill))
        .flatten();

    // Track worker occupancy and the prompt's contribution to active load.
    let worker_load_guard = if track_dispatch_timestamps {
        prefill.timestamped_load_guard()
    } else {
        prefill.load_guard()
    };
    let active_request_guard = ctx.router_inflight_load.register_aged(
        prefill.id.clone(),
        prefill.url.clone(),
        request.input_token_count,
        0,
        request_started_at.elapsed(),
    );
    // Attribute the outcome to the worker supplying the client-visible response.
    let metrics = DispatchMetrics::new(
        ctx,
        request,
        decode.as_deref().unwrap_or(&prefill),
        request_started_at,
        duration,
    );
    let pd_prefill = decode.is_some().then(|| prefill.id.clone());
    // Both PD workers receive the same bootstrap room to coordinate KV transfer.
    let pd = decode.map(|decode| {
        let bootstrap = BootstrapFields {
            host: prefill.bootstrap_host().to_string(),
            port: prefill.bootstrap_port(),
            room: match prefill_rank {
                Some(rank) => generate_room_id_for_rank(rank, prefill.dp_ranks()),
                None => generate_room_id(),
            },
        };
        (decode, bootstrap)
    });
    let path = request.path;
    let engine_rid = request.engine_rid();
    let additions = Additions {
        rid: engine_rid.clone(),
        bootstrap: pd.as_ref().map(|(_, bootstrap)| bootstrap.clone()),
        sampling_defaults: request.sampling_defaults(),
        routed_dp_rank: None,
        disagg_prefill_dp_rank: None,
    };
    let body = request.outgoing_body(
        &ctx.metrics,
        pd.as_ref().map(|(_, bootstrap)| bootstrap),
        engine_rid.as_deref(),
    )?;
    let prefill_leg = Leg::new(
        dp_aware,
        headers.clone(),
        &body,
        &additions,
        prefill_rank,
        None,
    );
    let prefill_load_guards = (
        worker_load_guard,
        active_request_guard,
        prefill_rank.map(|rank| rank_guard(&prefill, rank, ctx.config.model.dp_rank_policy)),
    );

    // In PD mode, prefill runs independently and decode supplies the client response.
    let stream_abort = CancellationToken::new();
    let decode_slot = (pd.is_some() && ctx.decode_gate.is_enabled() && engine_rid.is_some())
        .then(DecodeSlot::default);
    let mut unanswered = ReleaseOnDrop(decode_slot.clone());
    let (response_worker, response_leg, response_load_guards, prefill_task) =
        if let Some((decode, bootstrap)) = pd {
            let task = spawn_prefill_request(
                transport.clone(),
                ctx,
                &metrics,
                Arc::clone(&prefill),
                path,
                prefill_leg,
                prefill_load_guards,
                bootstrap.room,
                stream_abort.clone(),
                decode_slot.clone(),
            );
            // Counted from arrival, so decode selection sees requests waiting here.
            let decode_load = decode.load_guard();
            if let Some(slot) = &decode_slot {
                let mut abort = ctx.proxy.abort_on_drop(
                    &prefill.url,
                    prefill.protocol(),
                    &headers,
                    engine_rid.as_deref(),
                );
                admit_decode(
                    ctx,
                    request,
                    &prefill,
                    prefill_rank,
                    request_started_at,
                    slot,
                    &stream_abort,
                )
                .await?;
                abort.disarm();
            }
            let decode_policy = ctx.config.model.decode_dp_rank_policy();
            let decode_rank = dp_aware
                .then(|| {
                    let rank_tokens = rank_tokens(ctx, &decode, decode_policy);
                    select_dp_rank(&decode, None, &[], None, &rank_tokens, decode_policy)
                })
                .flatten();
            let decode_load_guards = (
                decode_load,
                ctx.router_inflight_load.register_aged(
                    decode.id.clone(),
                    decode.url.clone(),
                    0,
                    1,
                    request_started_at.elapsed(),
                ),
                decode_rank.map(|rank| rank_guard(&decode, rank, decode_policy)),
            );
            let decode_leg = Leg::new(
                dp_aware,
                headers,
                &body,
                &additions,
                decode_rank,
                prefill_rank,
            );
            (
                decode,
                decode_leg,
                decode_load_guards,
                Some((task, prefill)),
            )
        } else {
            (prefill, prefill_leg, prefill_load_guards, None)
        };

    // In PD mode, prefill can finish before decode. Watch the registration
    // held by the response so expiration remains live for its full lifetime.
    let expiration_token = response_load_guards.1.cancel_token().clone();
    let response = transport.send(
        ctx,
        &response_worker,
        path,
        response_leg,
        engine_rid.as_deref(),
        response_load_guards,
        &metrics,
        expiration_token.clone(),
        stream_abort.clone(),
        decode_slot,
    );
    // A logprob merge needs prefill's body, so it waits for prefill too.
    let wait_for_prefill = ctx.config.proxy.stream_after_prefill || request.merges_input_logprobs;
    let dispatch = async {
        match prefill_task {
            Some((task, prefill)) => {
                forward_pd::<T>(task, prefill, response, wait_for_prefill, stream_abort).await
            }
            None => (response.await, None, None),
        }
    };
    // A ready response wins if request expiration fires in the same poll.
    let (result, blamed_prefill, prefill_body) = tokio::select! {
        biased;
        dispatch = dispatch => dispatch,
        _ = expiration_token.cancelled() => {
            let model = metrics.model.clone();
            (Err(ApiError::StaleRequestExpired { model }), None, None)
        }
    };
    if matches!(dispatch_outcome::<T>(&result), RequestOutcome::Success) {
        unanswered.0 = None;
    }
    // A 2xx stream is already the client's; any other success or client error is final too.
    let retryable = matches!(
        dispatch_outcome::<T>(&result),
        RequestOutcome::Error | RequestOutcome::Backpressure
    );
    let retry_excluding = match (&blamed_prefill, pd_prefill) {
        _ if !retryable => Vec::new(),
        // The other PD side may still hold a caller's rid, which an engine refuses twice.
        (_, Some(prefill)) if request.caller_set_rid => vec![prefill, response_worker.id.clone()],
        (Some(blame), _) => vec![blame.prefill.id.clone()],
        (None, _) => vec![response_worker.id.clone()],
    };
    let result = match result {
        Ok(response) => Ok(T::respond(request, response, metrics.streaming, prefill_body).await),
        result => result,
    };
    let log_context =
        metrics.record_dispatch_result::<T>(&result, engine_rid, blamed_prefill.as_ref());
    Ok(Dispatched {
        result,
        log_context,
        decode_url_header,
        retry_excluding,
    })
}

/// Whether `prefill` answers this request with no decode: the operator opted
/// in, the engine reports it can, and the request wants at most one token. A
/// request with no bootstrap fields is then plain to prefill, which samples
/// its one token, finishes it and caches the prompt.
fn prefill_answers_alone(ctx: &AppContext, request: &PreparedRequest, prefill: &Worker) -> bool {
    ctx.config.proxy.one_token_on_prefill_only
        && prefill.mode() == WorkerMode::Prefill
        && prefill.prefill_answers_alone()
        && request.wants_at_most_one_token()
}

async fn admit_decode(
    ctx: &AppContext,
    request: &PreparedRequest,
    prefill: &Worker,
    rank: Option<u32>,
    request_started_at: Instant,
    slot: &DecodeSlot,
    prefill_failed: &CancellationToken,
) -> Result<(), ApiError> {
    let budget = ctx
        .router_inflight_load
        .stale_request_timeout()
        .saturating_sub(request_started_at.elapsed());
    let admit = ctx.decode_gate.admit(&prefill.id, rank, slot);
    tokio::select! {
        admitted = tokio::time::timeout(budget, admit) => admitted.map_err(|_| {
            ctx.metrics
                .record_stale_request(StaleRequestOutcome::Expired);
            ApiError::StaleRequestExpired {
                model: request.model.0.clone(),
            }
        }),
        () = prefill_failed.cancelled() => Ok(()),
    }
}

struct ReleaseOnDrop(Option<DecodeSlot>);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        if let Some(slot) = &self.0 {
            slot.release();
        }
    }
}

fn release_on_first_byte(
    slot: Option<DecodeSlot>,
    first_byte: Box<dyn FnOnce() + Send + 'static>,
) -> Box<dyn FnOnce() + Send + 'static> {
    match slot {
        Some(slot) => Box::new(move || {
            slot.release();
            first_byte();
        }),
        None => first_byte,
    }
}

/// How the selected workers are reached: HTTP clients over HTTP, gRPC clients over gRPC.
trait Transport: Clone + Send + Sync + 'static {
    type Response: Send + 'static;

    fn status(response: &Self::Response) -> u16;
    /// The client's response; `prefill_body` is a PD prefill's, when it completed first.
    fn respond(
        request: &mut PreparedRequest,
        response: Self::Response,
        streaming: bool,
        prefill_body: Option<Bytes>,
    ) -> impl Future<Output = Self::Response> + Send;

    /// Send to the worker whose response the client receives.
    #[allow(clippy::too_many_arguments)]
    fn send(
        self,
        ctx: &AppContext,
        worker: &Worker,
        path: &'static str,
        leg: Leg,
        engine_rid: Option<&str>,
        load_guards: LoadGuards,
        metrics: &DispatchMetrics,
        expiration: CancellationToken,
        stream_abort: CancellationToken,
        decode_slot: Option<DecodeSlot>,
    ) -> impl Future<Output = Result<Self::Response, ApiError>> + Send;

    /// Run a PD prefill to completion and judge it.
    fn prefill(
        self,
        proxy: Arc<Proxy>,
        worker: Arc<Worker>,
        path: &'static str,
        leg: Leg,
    ) -> impl Future<Output = PrefillOutcome<Self::Response>> + Send;

    /// Returns `(response, true)` only when decode failed specifically due to a
    /// propagated pre-sender prefill bootstrap failure (JSON 500 or first SSE
    /// error frame carrying `PD_PREFILL_BOOTSTRAP_FAILED:`), replaying any
    /// peeked bytes without buffering the rest of a healthy stream.
    fn inspect_prefill_bootstrap_failure(
        response: Self::Response,
    ) -> impl Future<Output = (Self::Response, bool)> + Send;
}

const PREFILL_BOOTSTRAP_FAILURE_MARKER: &str = "PD_PREFILL_BOOTSTRAP_FAILED:";

fn json_error_has_bootstrap_marker(bytes: &[u8]) -> bool {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return false;
    };
    let native_abort_msg = val.pointer("/meta_info/finish_reason").and_then(|fr| {
        let is_abort = fr.get("type").and_then(|v| v.as_str()) == Some("abort");
        let is_500 = fr.get("status_code").and_then(|v| v.as_u64()) == Some(500);
        if is_abort && is_500 {
            fr.get("message").and_then(|v| v.as_str())
        } else {
            None
        }
    });
    let msg = val
        .pointer("/error/message")
        .and_then(|v| v.as_str())
        .or_else(|| val.get("message").and_then(|v| v.as_str()))
        .or_else(|| val.get("detail").and_then(|v| v.as_str()))
        .or(native_abort_msg);
    msg.is_some_and(|m| m.contains(PREFILL_BOOTSTRAP_FAILURE_MARKER))
}

fn first_sse_event_has_bootstrap_marker(buf: &[u8]) -> bool {
    if !sse::has_error_event(buf) {
        return false;
    }
    let text = String::from_utf8_lossy(buf);
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        if json_error_has_bootstrap_marker(data.trim().as_bytes()) {
            return true;
        }
    }
    false
}

/// One worker's request: the HTTP body, and the same additions as typed fields.
struct Leg {
    headers: HeaderMap,
    body: Bytes,
    additions: Additions,
}

impl Leg {
    fn new(
        dp_aware: bool,
        headers: HeaderMap,
        body: &Bytes,
        additions: &Additions,
        rank: Option<u32>,
        prefill_rank: Option<u32>,
    ) -> Self {
        let (headers, body) = with_dp_rank(dp_aware, headers, body, rank, prefill_rank);
        let routed_dp_rank = dp_aware.then_some(rank);
        let additions = Additions {
            routed_dp_rank,
            disagg_prefill_dp_rank: prefill_rank,
            ..additions.clone()
        };
        Self {
            headers,
            body,
            additions,
        }
    }
}

#[derive(Clone, Copy)]
struct Http;

impl Transport for Http {
    type Response = Response<Body>;
    async fn respond(
        request: &mut PreparedRequest,
        response: Self::Response,
        streaming: bool,
        prefill_body: Option<Bytes>,
    ) -> Self::Response {
        if request.responder.is_some() {
            super::openai::respond(&mut request.responder, response, streaming).await
        } else if let Some(prefill_body) = prefill_body.filter(|_| request.merges_input_logprobs) {
            merge_input_logprobs(&prefill_body, response).await
        } else {
            response
        }
    }

    fn status(response: &Response<Body>) -> u16 {
        response.status().as_u16()
    }

    #[allow(clippy::too_many_arguments)]
    async fn send(
        self,
        ctx: &AppContext,
        worker: &Worker,
        path: &'static str,
        leg: Leg,
        engine_rid: Option<&str>,
        load_guards: LoadGuards,
        metrics: &DispatchMetrics,
        expiration: CancellationToken,
        stream_abort: CancellationToken,
        decode_slot: Option<DecodeSlot>,
    ) -> Result<Response<Body>, ApiError> {
        forward_to_response_worker(
            ctx,
            worker,
            path,
            &leg.headers,
            leg.body,
            engine_rid,
            load_guards,
            metrics,
            expiration,
            stream_abort,
            decode_slot,
        )
        .await
    }

    async fn prefill(
        self,
        proxy: Arc<Proxy>,
        worker: Arc<Worker>,
        path: &'static str,
        leg: Leg,
    ) -> PrefillOutcome {
        let result = proxy
            .forward_json_to(
                &worker.url,
                worker.protocol(),
                &worker.breaker,
                path,
                &leg.headers,
                leg.body,
                None,
            )
            .await;
        prefill_outcome(result).await
    }

    async fn inspect_prefill_bootstrap_failure(response: Self::Response) -> (Self::Response, bool) {
        if response.status() == StatusCode::INTERNAL_SERVER_ERROR {
            let (parts, body) = response.into_parts();
            let mut stream = body.into_data_stream();
            let mut peeked: Vec<Bytes> = Vec::new();
            let mut buf: Vec<u8> = Vec::new();
            let mut exceeded = false;

            while let Some(next) = stream.next().await {
                match next {
                    Ok(chunk) => {
                        if buf.len().saturating_add(chunk.len()) > 64 * 1024 {
                            peeked.push(chunk);
                            exceeded = true;
                            break;
                        }
                        buf.extend_from_slice(&chunk);
                        peeked.push(chunk);
                    }
                    Err(err) => {
                        let prefix = futures::stream::iter(peeked.into_iter().map(Ok));
                        let tail = futures::stream::once(async move { Err(err) }).chain(stream);
                        return (
                            Response::from_parts(parts, Body::from_stream(prefix.chain(tail))),
                            false,
                        );
                    }
                }
            }
            if exceeded {
                let replayed = futures::stream::iter(peeked.into_iter().map(Ok)).chain(stream);
                return (
                    Response::from_parts(parts, Body::from_stream(replayed)),
                    false,
                );
            }
            let matched = json_error_has_bootstrap_marker(&buf);
            return (Response::from_parts(parts, Body::from(buf)), matched);
        }

        let is_sse = response.status().is_success()
            && response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"));
        if !is_sse {
            return (response, false);
        }

        let (parts, body) = response.into_parts();
        let mut stream = body.into_data_stream();
        let mut peeked: Vec<Bytes> = Vec::new();
        let mut buf: Vec<u8> = Vec::new();
        let mut matched = false;

        while let Some(next) = stream.next().await {
            match next {
                Ok(chunk) => {
                    buf.extend_from_slice(&chunk);
                    peeked.push(chunk);
                    if buf.windows(2).any(|w| w == b"\n\n")
                        || buf.windows(4).any(|w| w == b"\r\n\r\n")
                        || buf.len() >= 64 * 1024
                    {
                        matched = first_sse_event_has_bootstrap_marker(&buf);
                        break;
                    }
                }
                Err(err) => {
                    let prefix = futures::stream::iter(peeked.into_iter().map(Ok));
                    let tail = futures::stream::once(async move { Err(err) }).chain(stream);
                    return (
                        Response::from_parts(parts, Body::from_stream(prefix.chain(tail))),
                        false,
                    );
                }
            }
        }
        if !matched && !buf.is_empty() && buf.len() < 64 * 1024 {
            matched = first_sse_event_has_bootstrap_marker(&buf);
        }

        let replayed = futures::stream::iter(peeked.into_iter().map(Ok)).chain(stream);
        (
            Response::from_parts(parts, Body::from_stream(replayed)),
            matched,
        )
    }
}

/// Decode's response with prefill's `meta_info.input_token_logprobs` before
/// its own. A failure status, or a body without both lists, passes through;
/// an unreadable decode body is a 502.
async fn merge_input_logprobs(prefill_body: &[u8], response: Response<Body>) -> Response<Body> {
    if !response.status().is_success() {
        return response;
    }
    let (parts, body) = response.into_parts();
    let Ok(decode_body) = axum::body::to_bytes(body, usize::MAX).await else {
        let mut response = Response::new(Body::empty());
        *response.status_mut() = StatusCode::BAD_GATEWAY;
        return response;
    };
    let body =
        prepend_prefill_logprobs(prefill_body, &decode_body).map_or(decode_body, Bytes::from);
    Response::from_parts(parts, Body::from(body))
}

fn prepend_prefill_logprobs(prefill_body: &[u8], decode_body: &[u8]) -> Option<Vec<u8>> {
    const LOGPROBS: &str = "/meta_info/input_token_logprobs";
    let prefill: serde_json::Value = serde_json::from_slice(prefill_body).ok()?;
    let mut decode: serde_json::Value = serde_json::from_slice(decode_body).ok()?;
    let prefill_logprobs = prefill.pointer(LOGPROBS)?.as_array()?;
    let decode_logprobs = decode.pointer_mut(LOGPROBS)?.as_array_mut()?;
    decode_logprobs.splice(0..0, prefill_logprobs.iter().cloned());
    serde_json::to_vec(&decode).ok()
}

/// Forwards the shared Generate request to the selected engines.
#[derive(Clone)]
struct Grpc(Arc<GenerateRequest>);

impl Transport for Grpc {
    type Response = GrpcResponse;
    async fn respond(
        _request: &mut PreparedRequest,
        response: Self::Response,
        _streaming: bool,
        _prefill_body: Option<Bytes>,
    ) -> Self::Response {
        response
    }

    fn status(response: &Self::Response) -> u16 {
        response.status.as_u16()
    }

    async fn send(
        self,
        ctx: &AppContext,
        worker: &Worker,
        _path: &'static str,
        leg: Leg,
        engine_rid: Option<&str>,
        load_guards: LoadGuards,
        metrics: &DispatchMetrics,
        expiration: CancellationToken,
        stream_abort: CancellationToken,
        decode_slot: Option<DecodeSlot>,
    ) -> Result<Self::Response, ApiError> {
        let (guards, on_first_byte, on_stream_end): (Box<dyn Send + 'static>, _, _) =
            if metrics.streaming {
                (
                    Box::new((load_guards, metrics.stream_duration_guard())),
                    Some(release_on_first_byte(
                        decode_slot,
                        metrics.first_byte_callback(),
                    )),
                    Some(metrics.stream_end_callback(worker.url.clone())),
                )
            } else {
                (Box::new(load_guards), None, None)
            };
        ctx.proxy
            .forward_grpc(
                worker,
                &self.0,
                &leg.headers,
                &leg.additions,
                engine_rid,
                metrics.streaming,
                Some(guards),
                on_first_byte,
                on_stream_end,
                Some(expiration),
                Some(stream_abort),
            )
            .await
    }

    async fn prefill(
        self,
        proxy: Arc<Proxy>,
        worker: Arc<Worker>,
        _path: &'static str,
        leg: Leg,
    ) -> PrefillOutcome<Self::Response> {
        let (headers, additions) = (&leg.headers, &leg.additions);
        let result = proxy
            .forward_grpc(
                &worker, &self.0, headers, additions, None, false, None, None, None, None, None,
            )
            .await;
        let status = match result {
            Ok(response) if response.status.is_success() => {
                let replies: Vec<_> = response.replies.collect().await;
                let mut scanner = ErrorEventScanner::default();
                let clean = replies.iter().all(|reply| {
                    reply
                        .as_ref()
                        .is_ok_and(|reply| !reply.is_error_event(&mut scanner))
                });
                if clean {
                    return PrefillOutcome::Completed(None);
                }
                response.status
            }
            Ok(response)
                if matches!(
                    outcome_from_status(response.status.as_u16()),
                    RequestOutcome::Error
                ) =>
            {
                response.status
            }
            result => return PrefillOutcome::Failed(result),
        };
        PrefillOutcome::Failed(Err(ApiError::PrefillFailed {
            status: Some(status),
        }))
    }

    async fn inspect_prefill_bootstrap_failure(response: Self::Response) -> (Self::Response, bool) {
        (response, false)
    }
}

/// Rank for the worker that computes the prompt; decode gets its KV from
/// prefill, so it is placed by load alone.
fn prompt_dp_rank(
    ctx: &AppContext,
    request: &PreparedRequest,
    headers: &HeaderMap,
    worker: &Worker,
) -> Option<u32> {
    if worker.dp_ranks() <= 1 {
        return None;
    }
    let model = &ctx.config.model;
    let sticky = model.sticky.as_ref().map(|c| c.header_name.as_str());
    let session = model
        .affinity
        .as_ref()
        .map(|c| c.session_id_header.as_str());
    let key = [sticky, session]
        .into_iter()
        .flatten()
        .find_map(|name| nonempty_header(headers, name));
    let placement = match (key, &ctx.dp_rank_prefix_provider, &request.tokens) {
        (None, Some(provider), Some(tokens)) => {
            provider.rank_depths(&tokens.ids, &request.cache_namespace, &worker.url)
        }
        _ => RankDepths::default(),
    };
    let rank_tokens = rank_tokens(ctx, worker, model.dp_rank_policy);
    let rank = select_dp_rank(
        worker,
        key,
        &placement.depths,
        placement.preferred,
        &rank_tokens,
        model.dp_rank_policy,
    );
    if let (Some(rank), Some(provider), Some(tokens)) =
        (rank, &ctx.dp_rank_prefix_provider, &request.tokens)
    {
        provider.record_rank(&tokens.ids, &request.cache_namespace, &worker.url, rank);
    }
    rank
}

/// KV tokens per rank of `worker` when `policy` is `least_tokens`: what each
/// rank is expected to hold, from the engine's fresh readings and this
/// router's dispatches since them.
/// Empty under any other policy, and while any rank lacks a fresh reading,
/// which makes the selector fall back to its in-flight count.
fn rank_tokens(ctx: &AppContext, worker: &Worker, policy: DpRankPolicy) -> Vec<(u32, u64)> {
    if policy != DpRankPolicy::LeastTokens || worker.dp_ranks() <= 1 {
        return Vec::new();
    }
    ctx.engine_reported_load
        .fresh_rank_loads(&worker.url, Instant::now())
        .map_or_else(Vec::new, |loads| expected_rank_tokens(worker, &loads))
}

/// Holds the rank slot; stamped under `least_tokens` so later selections can
/// count it against the engine's last reading.
fn rank_guard(worker: &Worker, rank: u32, policy: DpRankPolicy) -> DpRankGuard {
    if policy == DpRankPolicy::LeastTokens {
        worker.dp_rank_timestamped_guard(rank)
    } else {
        worker.dp_rank_guard(rank)
    }
}

/// Under `--dp-aware` the router owns the rank: the header pins it for chat, and
/// the body's `routed_dp_rank`, which `/generate` reads instead, carries it or
/// null to unpin.
/// Decode's body also names the pinned prefill rank, so decode need not look it up.
fn with_dp_rank(
    dp_aware: bool,
    mut headers: HeaderMap,
    body: &Bytes,
    rank: Option<u32>,
    prefill_rank: Option<u32>,
) -> (HeaderMap, Bytes) {
    if !dp_aware {
        return (headers, body.clone());
    }
    if let Some(rank) = rank {
        headers.insert(X_DATA_PARALLEL_RANK, HeaderValue::from(rank));
    }
    let rank = rank.map_or_else(|| "null".to_owned(), |rank| rank.to_string());
    let mut fields = vec![("routed_dp_rank", rank)];
    fields.extend(prefill_rank.map(|rank| ("disagg_prefill_dp_rank", rank.to_string())));
    let body = append_fields(body, &fields).unwrap_or_else(|| body.clone());
    (headers, body)
}

fn parse_decode_url_header(decode_url: &str) -> Option<HeaderValue> {
    HeaderValue::from_str(decode_url)
        .map_err(|error| {
            tracing::warn!(
                decode_url = %decode_url,
                %error,
                "decode worker URL rejected by header parser; sending request without decode hint",
            );
        })
        .ok()
}

/// How a prefill ended.
#[derive(Debug)]
enum PrefillOutcome<R = Response<Body>> {
    /// Succeeded, with its HTTP body.
    Completed(Option<Bytes>),
    /// Its client-visible failure.
    Failed(Result<R, ApiError>),
}

/// Runs prefill to completion even if the client disconnects. A failure also
/// aborts decode's stream until its first token, which proves KV transfer completed.
#[allow(clippy::too_many_arguments)]
fn spawn_prefill_request<T: Transport>(
    transport: T,
    ctx: &AppContext,
    metrics: &DispatchMetrics,
    prefill_worker: Arc<Worker>,
    path: &'static str,
    leg: Leg,
    load_guards: LoadGuards,
    bootstrap_room: u64,
    stream_abort: CancellationToken,
    slot: Option<DecodeSlot>,
) -> tokio::task::JoinHandle<PrefillOutcome<T::Response>> {
    let proxy = Arc::clone(&ctx.proxy);
    let (registry, model) = (Arc::clone(&metrics.registry), metrics.model.clone());
    tokio::spawn(async move {
        let _load_guards = load_guards;
        let prefill = transport
            .prefill(proxy, Arc::clone(&prefill_worker), path, leg)
            .await;
        if let Some(slot) = &slot {
            slot.release();
        }
        let failure = match &prefill {
            PrefillOutcome::Completed(_) => None,
            PrefillOutcome::Failed(failure) => Some(failure),
        };
        let prefill_url = &prefill_worker.url;
        let outcome = failure.map_or(RequestOutcome::Success, dispatch_outcome::<T>);
        registry.record_worker_request(prefill_url, &model, WorkerModeLabel::Prefill, outcome);
        match failure {
            None => tracing::debug!(%prefill_url, bootstrap_room, "prefill side completed"),
            Some(Ok(response)) => tracing::debug!(
                %prefill_url, bootstrap_room, status = T::status(response),
                "prefill rejected the request",
            ),
            Some(Err(error)) => {
                tracing::warn!(%prefill_url, bootstrap_room, %error, "prefill failed")
            }
        }
        if failure.is_some() {
            stream_abort.cancel();
        }
        prefill
    })
}

/// Client errors and backpressure pass through; only a prefill fault becomes
/// `prefill_failed`.
async fn prefill_outcome(result: Result<Response<Body>, ApiError>) -> PrefillOutcome {
    let status = match result {
        // A streaming prefill reports a late failure as a 200 carrying an SSE
        // error event; one with a 4xx code is the engine refusing the request.
        Ok(response) if response.status().is_success() => {
            let status = response.status();
            match axum::body::to_bytes(response.into_body(), usize::MAX).await {
                Ok(body) if !sse::has_error_event(&body) => {
                    return PrefillOutcome::Completed(Some(body))
                }
                Ok(body) => match sse::client_error_event(&body) {
                    Some((status, error)) => {
                        let mut response = Response::new(Body::from(error));
                        *response.status_mut() = status;
                        let json = HeaderValue::from_static("application/json");
                        response.headers_mut().insert(CONTENT_TYPE, json);
                        return PrefillOutcome::Failed(Ok(response));
                    }
                    None => status,
                },
                Err(_) => status,
            }
        }
        Ok(response)
            if matches!(
                outcome_from_status(response.status().as_u16()),
                RequestOutcome::Error
            ) =>
        {
            response.status()
        }
        result => return PrefillOutcome::Failed(result),
    };
    PrefillOutcome::Failed(Err(ApiError::PrefillFailed {
        status: Some(status),
    }))
}

/// Prefill's failure ended the request, so the client-visible outcome belongs to
/// `prefill` rather than to the decode worker the dispatch had selected.
struct Blame {
    prefill: Arc<Worker>,
    /// Whether decode had already reached the wire when it was dropped. False
    /// only if prefill failed before decode's future was ever polled, which is
    /// a pre-dispatch drop and must stay uncounted.
    decode_dispatched: bool,
}

/// Returns decode's response as soon as decode answers, or with
/// `wait_for_prefill` once prefill also completes, unless prefill fails
/// first; then prefill's failure is returned along with the blamed prefill.
/// If decode fails first while prefill is still running, holds decode's failure
/// until prefill resolves so a prefill client error (e.g. encoder 400) is not
/// masked as a retryable decode 500.
async fn forward_pd<T: Transport>(
    mut task: tokio::task::JoinHandle<PrefillOutcome<T::Response>>,
    prefill: Arc<Worker>,
    decode: impl Future<Output = Result<T::Response, ApiError>>,
    wait_for_prefill: bool,
    stream_abort: CancellationToken,
) -> (Result<T::Response, ApiError>, Option<Blame>, Option<Bytes>) {
    // Set on decode's first poll, which is where `forward_to_response_worker`
    // begins and the request reaches the worker. Read from the same task, so
    // `Relaxed` needs no ordering beyond what the select already gives.
    let dispatched = AtomicBool::new(false);
    let decode = async {
        dispatched.store(true, Ordering::Relaxed);
        match decode.await {
            Ok(resp) => {
                let (resp, matched) = T::inspect_prefill_bootstrap_failure(resp).await;
                (Ok(resp), matched)
            }
            Err(err) => (Err(err), false),
        }
    };
    let mut decode = std::pin::pin!(decode);
    let blame = |prefill| {
        Some(Blame {
            prefill,
            decode_dispatched: dispatched.load(Ordering::Relaxed),
        })
    };
    let mut held = None;
    loop {
        tokio::select! {
            biased;
            outcome = &mut task => return match outcome {
                Ok(PrefillOutcome::Completed(body)) => match held {
                    Some(response) => (response, None, body),
                    None => (decode.await.0, None, body),
                },
                Ok(PrefillOutcome::Failed(failure)) => (failure, blame(prefill), None),
                Err(_) => match held {
                    Some(response) => (response, None, None),
                    None => (Err(ApiError::PrefillFailed { status: None }), blame(prefill), None),
                },
            },
            // Dropping the handle leaves prefill running.
            (response, is_bootstrap_fail) = &mut decode, if held.is_none() => {
                if is_bootstrap_fail || stream_abort.is_cancelled() {
                    held = Some(response);
                    continue;
                }
                let decode_fast_fail = matches!(
                    dispatch_outcome::<T>(&response),
                    RequestOutcome::Error | RequestOutcome::Backpressure
                );
                if decode_fast_fail || !wait_for_prefill {
                    return (response, None, None);
                }
                held = Some(response);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn forward_to_response_worker(
    ctx: &AppContext,
    worker: &Worker,
    path: &str,
    headers: &HeaderMap,
    body: Bytes,
    engine_rid: Option<&str>,
    load_guards: LoadGuards,
    metrics: &DispatchMetrics,
    expiration: CancellationToken,
    stream_abort: CancellationToken,
    decode_slot: Option<DecodeSlot>,
) -> Result<Response<Body>, ApiError> {
    if metrics.streaming {
        // Load and duration guards live until the SSE pump ends, not just until headers arrive.
        let stream_guards: Box<dyn Send + 'static> =
            Box::new((load_guards, metrics.stream_duration_guard()));
        let first_byte = release_on_first_byte(decode_slot, metrics.first_byte_callback());
        ctx.proxy
            .forward_streaming_to(
                &worker.url,
                worker.protocol(),
                &worker.breaker,
                path,
                headers,
                body,
                engine_rid,
                Some(stream_guards),
                Some(first_byte),
                Some(metrics.stream_end_callback(worker.url.clone())),
                Some(expiration),
                Some(stream_abort),
            )
            .await
    } else {
        // JSON forwarding reads the full response body before releasing load guards.
        let _load_guards = load_guards;
        ctx.proxy
            .forward_json_to(
                &worker.url,
                worker.protocol(),
                &worker.breaker,
                path,
                headers,
                body,
                engine_rid,
            )
            .await
    }
}

struct DispatchMetrics {
    registry: Arc<MetricsRegistry>,
    model: String,
    worker_url: String,
    mode: WorkerModeLabel,
    streaming: bool,
    media: MediaCounts,
    request_started_at: Instant,
    duration: Arc<RequestDurationGuard>,
}

impl DispatchMetrics {
    fn new(
        ctx: &AppContext,
        request: &PreparedRequest,
        response_worker: &Worker,
        request_started_at: Instant,
        duration: &Arc<RequestDurationGuard>,
    ) -> Self {
        Self {
            registry: Arc::clone(&ctx.metrics),
            model: request.model.0.clone(),
            worker_url: response_worker.url.clone(),
            mode: match response_worker.mode() {
                WorkerMode::Prefill => WorkerModeLabel::Prefill,
                WorkerMode::Decode => WorkerModeLabel::Decode,
                WorkerMode::Plain => WorkerModeLabel::Plain,
            },
            streaming: request.streaming,
            media: request.media,
            request_started_at,
            duration: Arc::clone(duration),
        }
    }

    // TTFT uses the first successful stream chunk, measured from request arrival.
    fn first_byte_callback(&self) -> Box<dyn FnOnce() + Send + 'static> {
        let metrics = Arc::clone(&self.registry);
        let model = self.model.clone();
        let request_started_at = self.request_started_at;
        Box::new(move || metrics.observe_ttft(&model, request_started_at.elapsed().as_secs_f64()))
    }

    fn stream_duration_guard(&self) -> Arc<RequestDurationGuard> {
        Arc::clone(&self.duration)
    }

    fn stream_end_callback(
        &self,
        response_worker_url: String,
    ) -> Box<dyn FnOnce(StreamEnd) + Send + 'static> {
        let metrics = Arc::clone(&self.registry);
        let model = self.model.clone();
        Box::new(move |end| {
            if end.reason == StreamEndReason::Expired {
                metrics.record_stale_request(StaleRequestOutcome::Expired);
            }
            metrics.record_stream_outcome(&response_worker_url, &model, classify_stream_end(end));
        })
    }

    /// Logs a blamed prefill's failure against it; its task already recorded the outcome.
    fn record_dispatch_result<T: Transport>(
        &self,
        result: &Result<T::Response, ApiError>,
        engine_rid: Option<String>,
        blame: Option<&Blame>,
    ) -> RequestLogContext {
        if let Err(ApiError::StaleRequestExpired { .. }) = result {
            self.registry
                .record_stale_request(StaleRequestOutcome::Expired);
        }
        let outcome = dispatch_outcome::<T>(result);
        let worker_url = match blame {
            // The prefill task books its own outcome, so recording `outcome`
            // here would double-count it against prefill. Decode still has to
            // be accounted for: its dispatch reached the worker and was then
            // abandoned, and leaving it out would silently shrink decode's
            // dispatch counts during exactly the prefill incident an operator
            // is reading them to understand.
            Some(blame) => {
                if blame.decode_dispatched {
                    self.registry.record_worker_request(
                        &self.worker_url,
                        &self.model,
                        self.mode,
                        RequestOutcome::Cancelled,
                    );
                }
                &blame.prefill.url
            }
            None => {
                self.registry.record_worker_request(
                    &self.worker_url,
                    &self.model,
                    self.mode,
                    outcome,
                );
                &self.worker_url
            }
        };
        // The app middleware emits the access log and edge counters exactly once.
        RequestLogContext {
            worker_url: worker_url.clone(),
            model_id: self.model.clone(),
            streaming: self.streaming,
            outcome,
            engine_rid,
            media: self.media,
        }
    }
}

// HTTP status determines the outcome; router cancellations and dispatch failures stay distinct.
fn dispatch_outcome<T: Transport>(result: &Result<T::Response, ApiError>) -> RequestOutcome {
    match result {
        Ok(response) => outcome_from_status(T::status(response)),
        Err(ApiError::StaleRequestExpired { .. }) => RequestOutcome::Cancelled,
        // These 503s come from the router, not worker backpressure.
        Err(ApiError::BreakerOpen { .. } | ApiError::WorkerMisconfigured { .. }) => {
            RequestOutcome::Error
        }
        Err(error) => outcome_from_status(error.status_code().as_u16()),
    }
}

/// Records a dispatched request's total duration once its last holder drops:
/// the handler for JSON, the SSE pump once a stream ends, so every attempt
/// of a request shares one observation.
pub(super) struct RequestDurationGuard {
    metrics: Arc<MetricsRegistry>,
    model: String,
    request_started_at: Instant,
}

impl RequestDurationGuard {
    pub(super) fn new(ctx: &AppContext, model: &ModelId, request_started_at: Instant) -> Arc<Self> {
        Arc::new(Self {
            metrics: Arc::clone(&ctx.metrics),
            model: model.0.clone(),
            request_started_at,
        })
    }
}

impl Drop for RequestDurationGuard {
    fn drop(&mut self) {
        self.metrics
            .observe_request_duration(&self.model, self.request_started_at.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::WorkerSpec;
    use crate::workers::worker::EngineProfile;
    use axum::http::StatusCode;

    fn worker(mode: WorkerMode, prefill_answers_alone: bool) -> Worker {
        let spec = WorkerSpec {
            id: WorkerId("p".into()),
            url: "http://p:30000".into(),
            mode,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        };
        let profile = EngineProfile {
            prefill_answers_alone,
            ..EngineProfile::from(crate::workers::WireProtocol::default())
        };
        Worker::with_cb_config(spec, None, profile)
    }

    /// Skipping decode needs the operator's flag and a prefill engine that
    /// reports it can answer alone; an older engine keeps prefill and decode.
    #[test]
    fn prefill_answers_alone_needs_the_flag_and_the_engine() {
        let mut ctx = AppContext::stub();
        let mut request = PreparedRequest::test_generate(Some(1));
        let capable = worker(WorkerMode::Prefill, true);
        assert!(!prefill_answers_alone(&ctx, &request, &capable));

        ctx.config.proxy.one_token_on_prefill_only = true;
        assert!(prefill_answers_alone(&ctx, &request, &capable));
        assert!(!prefill_answers_alone(
            &ctx,
            &request,
            &worker(WorkerMode::Prefill, false)
        ));
        assert!(!prefill_answers_alone(
            &ctx,
            &request,
            &worker(WorkerMode::Plain, true)
        ));

        request.output_tokens = Some(2);
        assert!(!prefill_answers_alone(&ctx, &request, &capable));
    }

    #[tokio::test]
    async fn stream_after_prefill_waits_for_prefill() {
        let prefill = Arc::new(Worker::new(WorkerSpec {
            mode: WorkerMode::Prefill,
            ..Default::default()
        }));
        for wait in [false, true] {
            let done = Arc::new(AtomicBool::new(false));
            let finished = Arc::clone(&done);
            let task = tokio::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                finished.store(true, Ordering::SeqCst);
                PrefillOutcome::Completed(Some(Bytes::from_static(b"p")))
            });
            let decode = async { Ok(Response::new(Body::empty())) };
            let (response, blame, body) = forward_pd::<Http>(
                task,
                Arc::clone(&prefill),
                decode,
                wait,
                CancellationToken::new(),
            )
            .await;
            assert!(response.is_ok() && blame.is_none());
            assert_eq!(done.load(Ordering::SeqCst), wait);
            assert_eq!(body, wait.then(|| Bytes::from_static(b"p")));
        }
    }

    #[tokio::test]
    async fn decode_500_first_waits_for_prefill_400_client_error() {
        let prefill = Arc::new(Worker::new(WorkerSpec {
            mode: WorkerMode::Prefill,
            ..Default::default()
        }));
        let task = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let mut bad = Response::new(Body::from("bad image"));
            *bad.status_mut() = axum::http::StatusCode::BAD_REQUEST;
            PrefillOutcome::Failed(Ok(bad))
        });
        let decode = async {
            let body = serde_json::json!({
                "error": {
                    "message": "Decode handshake failed with PD_PREFILL_BOOTSTRAP_FAILED: Prefill bootstrap failed",
                    "type": "server_error",
                    "code": 500
                }
            })
            .to_string();
            let mut err = Response::new(Body::from(body));
            *err.status_mut() = axum::http::StatusCode::INTERNAL_SERVER_ERROR;
            Ok(err)
        };
        let (response, blame, _body) = forward_pd::<Http>(
            task,
            Arc::clone(&prefill),
            decode,
            false,
            CancellationToken::new(),
        )
        .await;
        let resp = response.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(blame.is_some());
        assert!(matches!(
            dispatch_outcome::<Http>(&Ok(resp)),
            RequestOutcome::ClientError
        ));
    }

    #[tokio::test]
    async fn decode_stream_sse_bootstrap_error_first_waits_for_prefill_400() {
        let prefill = Arc::new(Worker::new(WorkerSpec {
            mode: WorkerMode::Prefill,
            ..Default::default()
        }));
        let task = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let mut bad = Response::new(Body::from("bad image"));
            *bad.status_mut() = axum::http::StatusCode::BAD_REQUEST;
            PrefillOutcome::Failed(Ok(bad))
        });
        let decode = async {
            let sse_err = "data: {\"error\":{\"message\":\"Decode handshake failed with PD_PREFILL_BOOTSTRAP_FAILED: Prefill bootstrap failed\",\"type\":\"server_error\",\"code\":500}}\n\n";
            let mut resp = Response::new(Body::from(sse_err));
            *resp.status_mut() = axum::http::StatusCode::OK;
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            Ok(resp)
        };
        let (response, blame, _body) = forward_pd::<Http>(
            task,
            Arc::clone(&prefill),
            decode,
            false,
            CancellationToken::new(),
        )
        .await;
        let resp = response.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(blame.is_some());
    }

    #[tokio::test]
    async fn decode_503_returns_immediately_without_waiting_for_prefill() {
        let prefill = Arc::new(Worker::new(WorkerSpec {
            mode: WorkerMode::Prefill,
            ..Default::default()
        }));
        let finished = Arc::new(AtomicBool::new(false));
        let finished_flag = Arc::clone(&finished);
        let task = tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            finished_flag.store(true, Ordering::SeqCst);
            PrefillOutcome::Completed(None)
        });
        let decode = async {
            let mut err = Response::new(Body::from("overloaded"));
            *err.status_mut() = axum::http::StatusCode::SERVICE_UNAVAILABLE;
            Ok(err)
        };
        let (response, blame, _body) = forward_pd::<Http>(
            task,
            Arc::clone(&prefill),
            decode,
            true,
            CancellationToken::new(),
        )
        .await;
        let resp = response.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
        assert!(blame.is_none());
        assert!(!finished.load(Ordering::SeqCst));
    }

    fn sse(events: &[&str]) -> Result<Response<Body>, ApiError> {
        let body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
        Ok(Response::new(Body::from(body)))
    }

    async fn body_json(response: Response<Body>) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX);
        serde_json::from_slice(&bytes.await.unwrap()).unwrap()
    }

    fn assert_prefill_failed(outcome: PrefillOutcome) {
        match outcome {
            PrefillOutcome::Failed(Err(ApiError::PrefillFailed { status })) => {
                assert_eq!(status, Some(StatusCode::OK));
            }
            other => panic!("expected prefill_failed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn in_band_client_error_passes_through() {
        // As sglang's OpenAI entrypoints stream a 4xx abort (`create_streaming_error_response`).
        let error = r#"{"error": {"object": "error", "message": "Invalid grammar", "type": "BAD_REQUEST", "param": null, "code": 400}}"#;
        let PrefillOutcome::Failed(Ok(response)) = prefill_outcome(sse(&[error, "[DONE]"])).await
        else {
            panic!("expected the engine's response");
        };
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
        let expected: serde_json::Value = serde_json::from_str(error).unwrap();
        assert_eq!(body_json(response).await, expected);

        // As native `/generate` streams it (compact orjson): an abort finish reason with a status code.
        let native = r#"{"text":"","meta_info":{"finish_reason":{"type":"abort","message":"Invalid grammar","status_code":422}}}"#;
        let PrefillOutcome::Failed(Ok(response)) = prefill_outcome(sse(&[native, "[DONE]"])).await
        else {
            panic!("expected the engine's response");
        };
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            body_json(response).await,
            serde_json::json!({"error": {"message": "Invalid grammar", "code": 422}}),
        );
    }

    #[tokio::test]
    async fn in_band_server_error_stays_prefill_failed() {
        let error = r#"{"error": {"object": "error", "message": "boom", "type": "INTERNAL_SERVER_ERROR", "param": null, "code": 500}}"#;
        assert_prefill_failed(prefill_outcome(sse(&[error, "[DONE]"])).await);
        let native = r#"{"text":"","meta_info":{"finish_reason":{"type":"abort","message":"boom","status_code":503}}}"#;
        assert_prefill_failed(prefill_outcome(sse(&[native])).await);
    }

    #[tokio::test]
    async fn unparseable_in_band_error_stays_prefill_failed() {
        for event in [
            r#"{"error": {"message": "truncated", "code": 40"#,
            r#"{"error": {"message": "no code"}}"#,
            r#"{"error": {"message": "string code", "code": "400"}}"#,
            r#"{"error": {"message": "not a status", "code": 4000}}"#,
            r#"{"error": "bare string"}"#,
        ] {
            assert_prefill_failed(prefill_outcome(sse(&[event])).await);
        }
    }

    #[tokio::test]
    async fn clean_prefill_stream_is_not_a_failure() {
        let chunk = r#"{"choices": [{"delta": {"content": "{\"error\": {\"code\": 400}}"}}]}"#;
        assert!(matches!(
            prefill_outcome(sse(&[chunk, "[DONE]"])).await,
            PrefillOutcome::Completed(_)
        ));
    }
}
