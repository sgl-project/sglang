// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Plain and PD forwarding, including load tracking and streaming metrics.

use super::nonempty_header;
use super::pd_metadata::PrefillMetadata;
use super::preparation::{
    append_fields, generate_room_id, generate_room_id_for_rank, BootstrapFields, PreparedRequest,
};
use crate::config::{DpRankPolicy, PolicyKind};
use crate::discovery::{ModelId, WorkerId, WorkerMode};
use crate::policies::dp_rank::{filter_prefix_depths, select_and_guard_dp_rank, select_dp_rank};
use crate::proxy::grpc::{Additions, GrpcResponse};
use crate::proxy::sse::{self, ErrorEventScanner, PumpItem, StreamEnd, StreamEndReason};
use crate::proxy::{ClosedConnection, Proxy};
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::server::metrics::{
    classify_stream_end, outcome_from_status, MediaCounts, MetricsRegistry, RequestLogContext,
    RequestOutcome, StaleRequestOutcome, WorkerModeLabel,
};
use crate::server::spans::attr;
use crate::server::spans::stage_span;
use crate::state::kv_events::prefix_provider::{RadixTreePrefixProvider, RankDepths};
use crate::state::load_monitor::router_inflight_load::RouterInflightLoadGuard;
use crate::workers::{DecodeSlot, DpRankGuard, LoadGuard, Worker, WorkerRegistry};
use axum::body::Body;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Response, StatusCode};
use axum::response::IntoResponse;
use bytes::Bytes;
use futures::{Stream, StreamExt};
use sglang_api_types::api::v1::GenerateRequest;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;

// Expose the selected decode worker to both PD workers and the client.
const X_SGL_DECODE_URL: HeaderName = HeaderName::from_static("x-sgl-decode-url");
// SGLang's DP controller dispatches to this rank; it outranks `routed_dp_rank` in the body.
const X_DATA_PARALLEL_RANK: HeaderName = HeaderName::from_static("x-data-parallel-rank");
type LoadGuards = (LoadGuard, RouterInflightLoadGuard, Option<DpRankGuard>);

/// A plain worker, or a prefill worker paired with a decode worker for PD.
pub(super) struct SelectedWorkers {
    pub(super) cold_prefill_dp_rank: Option<usize>,
    pub(super) cold_reservation: Option<crate::policies_reorg::cache_aware::ColdReservation>,
    pub(super) prefill: Arc<Worker>,
    pub(super) decode: Option<Arc<Worker>>,
    pub(super) track_dispatch_timestamps: bool,
    pub(super) kimi_media_key: Option<i64>,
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
            if !super::has_untried_worker(ctx, &request.model, &excluded) {
                break;
            }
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
            .select_workers(ctx, request, &headers, &excluded, attempt)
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

/// One attempt on `workers`, sent again once if a PD leg's connection was
/// closed before it was answered: the engine may have taken the first copy in,
/// so the pair goes out with a new room and rid rather than as is. Not with a
/// caller's rid, which the other side may still hold with no abort to clear
/// it and an engine refuses twice: that close is an ordinary failure, and the
/// retry loop avoids the whole pair.
async fn dispatch<T: Transport>(
    transport: T,
    ctx: &AppContext,
    request: &mut PreparedRequest,
    workers: SelectedWorkers,
    headers: HeaderMap,
    request_started_at: Instant,
    duration: &Arc<RequestDurationGuard>,
) -> Result<Dispatched<T::Response>, ApiError> {
    let pd_closed = if request.caller_set_rid {
        ClosedConnection::Fail
    } else {
        ClosedConnection::Redispatch
    };
    let resend = SelectedWorkers {
        cold_prefill_dp_rank: workers.cold_prefill_dp_rank,
        cold_reservation: None,
        prefill: Arc::clone(&workers.prefill),
        decode: workers.decode.clone(),
        track_dispatch_timestamps: workers.track_dispatch_timestamps,
        kimi_media_key: workers.kimi_media_key,
    };
    let first = dispatch_once(
        transport.clone(),
        ctx,
        request,
        workers,
        headers.clone(),
        request_started_at,
        duration,
        pd_closed,
    )
    .await?;
    if !matches!(first.result, Err(ApiError::UpstreamClosed { .. })) {
        return Ok(first);
    }
    // A second closed connection is an ordinary failure for the retry loop.
    dispatch_once(
        transport,
        ctx,
        request,
        resend,
        headers,
        request_started_at,
        duration,
        ClosedConnection::Fail,
    )
    .await
}

/// One attempt on `workers`, under a span naming the worker that answers. In PD
/// mode the prefill span is a child of the dispatch span. The span ends with
/// the worker's answer, so its status says whether that attempt failed.
#[allow(clippy::too_many_arguments)]
async fn dispatch_once<T: Transport>(
    transport: T,
    ctx: &AppContext,
    request: &mut PreparedRequest,
    workers: SelectedWorkers,
    headers: HeaderMap,
    request_started_at: Instant,
    duration: &Arc<RequestDurationGuard>,
    pd_closed: ClosedConnection,
) -> Result<Dispatched<T::Response>, ApiError> {
    let span = stage_span!("router.dispatch", "client", 1);
    // `dispatch` runs directly under the request's root span: the spans of
    // the stages before it are entered only inside their own futures.
    let request_span = tracing::Span::current();
    if !span.is_none() {
        span.set_attribute(attr::GEN_AI_REQUEST_MODEL, request.model.0.clone());
    }
    let dispatched = match dispatch_attempt(
        transport,
        ctx,
        request,
        workers,
        headers,
        request_started_at,
        duration,
        pd_closed,
        &request_span,
        &span,
    )
    .instrument(span.clone())
    .await
    {
        Ok(dispatched) => dispatched,
        Err(error) => {
            // The attempt failed before the call to the worker this span
            // covers was sent; in PD mode the prefill leg has its own span.
            crate::server::spans::set_client_error(&span, "not_sent");
            return Err(error);
        }
    };
    T::record_call(&span, call_end(&dispatched.result));
    Ok(dispatched)
}

/// `pd_closed` is what a PD leg does when its connection is closed before an
/// answer; a plain request is resent as is.
#[allow(clippy::too_many_arguments)]
async fn dispatch_attempt<T: Transport>(
    transport: T,
    ctx: &AppContext,
    request: &mut PreparedRequest,
    workers: SelectedWorkers,
    mut headers: HeaderMap,
    request_started_at: Instant,
    duration: &Arc<RequestDurationGuard>,
    pd_closed: ClosedConnection,
    request_span: &tracing::Span,
    span: &tracing::Span,
) -> Result<Dispatched<T::Response>, ApiError> {
    let SelectedWorkers {
        cold_prefill_dp_rank,
        cold_reservation,
        prefill,
        decode,
        track_dispatch_timestamps,
        kimi_media_key,
    } = workers;
    let decode = decode.filter(|_| !prefill_answers_alone(ctx, request, &prefill));
    let path = request.path;
    if !span.is_none() {
        for attribute in T::client_span_attributes(decode.as_deref().unwrap_or(&prefill), path) {
            span.set_attribute(attribute.key, attribute.value);
        }
        // After the filter: a request the prefill answers alone never reaches decode.
        span.set_attribute(
            attr::WORKER_URL,
            decode.as_deref().unwrap_or(&prefill).url.clone(),
        );
        if decode.is_some() {
            span.set_attribute(attr::PREFILL_WORKER_URL, prefill.url.clone());
        }
    }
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

    // Track worker occupancy and the prompt's contribution to active load.
    let (reserved_load, reserved_rank) = match cold_reservation {
        Some(res) if res.worker_id == prefill.id => (Some(res.load), res.rank),
        _ => (None, None),
    };
    let (prefill_rank, prefill_rank_guard) = if dp_aware && !unpin_prefill {
        prompt_dp_rank(
            ctx,
            request,
            &headers,
            &prefill,
            cold_prefill_dp_rank,
            reserved_rank,
        )
        .unzip()
    } else {
        drop(reserved_rank);
        (None, None)
    };
    let worker_load_guard = if track_dispatch_timestamps {
        drop(reserved_load);
        prefill.timestamped_load_guard()
    } else {
        reserved_load.unwrap_or_else(|| prefill.load_guard())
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
        request_span,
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
    let engine_rid = request.engine_rid();
    let additions = Additions {
        rid: engine_rid.clone(),
        bootstrap: pd.as_ref().map(|(_, bootstrap)| bootstrap.clone()),
        sampling_defaults: request.sampling_defaults(),
        routed_dp_rank: None,
        disagg_prefill_dp_rank: None,
    };
    let decode_worker = pd.as_ref().map(|(decode, _)| decode.as_ref());
    request.keep_prefetch_for(std::iter::once(prefill.as_ref()).chain(decode_worker));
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
        pd_closed,
    );
    let prefill_load_guards = (worker_load_guard, active_request_guard, prefill_rank_guard);

    // In PD mode, prefill runs independently and decode supplies the client response.
    let stream_abort = CancellationToken::new();
    let decode_slot = (pd.is_some() && ctx.decode_gate.is_enabled() && engine_rid.is_some())
        .then(DecodeSlot::default);
    let mut unanswered = ReleaseOnDrop(decode_slot.clone());
    let (response_worker, response_leg, response_load_guards, prefill_task) =
        if let Some((decode, bootstrap)) = pd {
            let task = PrefillTask(Some(spawn_prefill_request(
                transport.clone(),
                ctx,
                &metrics,
                Arc::clone(&prefill),
                path,
                prefill_leg,
                engine_rid.clone(),
                prefill_load_guards,
                bootstrap.room,
                stream_abort.clone(),
                decode_slot.clone(),
                KimiPlacement::new(ctx, &prefill, kimi_media_key),
            )));
            // Counted from arrival, so decode selection sees requests waiting here.
            let decode_load = decode.pending_decode_load_guard();
            if let Some(slot) = &decode_slot {
                // Admitted under the dispatch span: a separate task would not
                // see it as its parent.
                let span = stage_span!("router.decode_admit", "internal", 1);
                if !span.is_none() {
                    span.set_attribute(attr::WORKER_URL, decode.url.clone());
                }
                let outcome = admit_decode(
                    ctx,
                    request,
                    &prefill,
                    prefill_rank,
                    request_started_at,
                    slot,
                    &stream_abort,
                )
                .instrument(span.clone())
                .await;
                if !span.is_none() {
                    let admitted = match &outcome {
                        Ok(true) => "admitted",
                        Ok(false) => "prefill_failed",
                        Err(_) => "expired",
                    };
                    span.set_attribute(attr::DECODE_ADMIT_OUTCOME, admitted);
                    if let Err(error) = &outcome {
                        let status = error.status_code().as_u16();
                        crate::server::spans::set_response_status(&span, status);
                    }
                }
                outcome?;
            }
            let decode_policy = ctx.config.model.decode_dp_rank_policy();
            let (decode_rank, decode_rank_guard) = dp_aware
                .then(|| {
                    if decode_policy == DpRankPolicy::LeastInFlight {
                        if let Some(rank) = live_decode_rank(ctx, &decode, Instant::now()) {
                            return Some((rank, rank_guard(ctx, &decode, rank, decode_policy)));
                        }
                    }
                    if decode_policy == DpRankPolicy::LeastTokens {
                        let loads = fresh_rank_loads(ctx, &decode, decode_policy);
                        select_and_guard_dp_rank(
                            &decode,
                            None,
                            &[],
                            None,
                            loads.as_deref(),
                            decode_policy,
                            request.input_token_count as u64,
                        )
                    } else {
                        let _lock = decode.lock_dp_rank_selection();
                        let rank = select_dp_rank(&decode, None, &[], None, &[], decode_policy)?;
                        Some((rank, rank_guard(ctx, &decode, rank, decode_policy)))
                    }
                })
                .flatten()
                .unzip();
            decode_load.record_decode_dispatch(decode_rank);
            let decode_load_guards = (
                decode_load,
                ctx.router_inflight_load.register_aged(
                    decode.id.clone(),
                    decode.url.clone(),
                    0,
                    1,
                    request_started_at.elapsed(),
                ),
                decode_rank_guard,
            );
            let decode_leg = Leg::new(
                dp_aware,
                headers,
                &body,
                &additions,
                decode_rank,
                prefill_rank,
                pd_closed,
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
        stream_abort,
        decode_slot,
    );
    // Native metadata computed by prefill must arrive before returning decode's response.
    let wait_for_prefill =
        ctx.config.proxy.stream_after_prefill || request.prefill_metadata.requested();
    let dispatch = async {
        match prefill_task {
            Some((task, prefill)) => {
                forward_pd::<T>(task, prefill, response, wait_for_prefill, metrics.streaming).await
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
pub(super) fn prefill_answers_alone(
    ctx: &AppContext,
    request: &PreparedRequest,
    prefill: &Worker,
) -> bool {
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
) -> Result<bool, ApiError> {
    let budget = ctx
        .router_inflight_load
        .stale_request_timeout()
        .saturating_sub(request_started_at.elapsed());
    let admit = ctx.decode_gate.admit(&prefill.id, rank, slot);
    tokio::select! {
        admitted = tokio::time::timeout(budget, admit) => admitted.map(|()| true).map_err(|_| {
            ctx.metrics
                .record_stale_request(StaleRequestOutcome::Expired);
            ApiError::StaleRequestExpired {
                model: request.model.0.clone(),
            }
        }),
        // Admission no longer matters once prefill has failed.
        () = prefill_failed.cancelled() => Ok(false),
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

    /// The attributes the client span of a call to `worker` requires.
    fn client_span_attributes(worker: &Worker, path: &str) -> Vec<opentelemetry::KeyValue>;
    /// Record on the client span of a call to a worker what the call ended
    /// with; returns whether the span now shows that the call failed.
    fn record_call(span: &tracing::Span, end: CallEnd<'_, Self::Response>) -> bool;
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

    /// Attach prefill's task to decode's 2xx `response`: detached once the
    /// response proves decode consumed the KV transfer, dropped (aborting
    /// prefill) if the response ends before that.
    fn hold_prefill(
        response: Self::Response,
        task: PrefillTask<Self::Response>,
        streaming: bool,
    ) -> Self::Response;

    /// Run a PD prefill to completion and judge it.
    fn prefill(
        self,
        proxy: Arc<Proxy>,
        worker: Arc<Worker>,
        path: &'static str,
        leg: Leg,
        engine_rid: Option<&str>,
    ) -> impl Future<Output = PrefillOutcome<Self::Response>> + Send;
}

/// Record placement for the same registration that processed the request.
struct KimiPlacement {
    key: i64,
    provider: RadixTreePrefixProvider,
    registry: Arc<WorkerRegistry>,
    worker: Arc<Worker>,
}

impl KimiPlacement {
    fn new(ctx: &AppContext, worker: &Arc<Worker>, key: Option<i64>) -> Option<Self> {
        Some(Self {
            key: key?,
            provider: ctx.radix_tree_prefix_provider.as_ref()?.clone(),
            registry: Arc::clone(&ctx.registry),
            worker: Arc::clone(worker),
        })
    }

    fn record(self) {
        self.registry.with_current_worker(&self.worker, || {
            self.provider
                .record_kimi_placement(self.key, &self.worker.url);
        });
    }
}

/// What a call to a worker ended with, as the client span of that call records
/// it.
struct CallEnd<'a, R> {
    /// The worker's response, when it is kept.
    response: Option<&'a R>,
    /// The status of an answer whose response is not kept, as a prefill leg
    /// read to its end.
    status: Option<u16>,
    /// The error the call ended with, when it ended with one.
    error: Option<&'a ApiError>,
}

/// The class of a failure that no status code shows: what a call ended with
/// when the worker never answered, or answered and then failed.
fn unshown_class(error: &ApiError) -> &'static str {
    match error {
        // The transport refused the call before a request left the router.
        ApiError::BreakerOpen { .. } | ApiError::WorkerMisconfigured { .. } => "not_sent",
        ApiError::UpstreamStatus { .. } => "upstream_body_incomplete",
        ApiError::PrefillFailed { .. } => "prefill_failed",
        _ => "no_response",
    }
}

fn call_end<R>(result: &Result<R, ApiError>) -> CallEnd<'_, R> {
    match result {
        Ok(response) => CallEnd {
            response: Some(response),
            status: None,
            error: None,
        },
        Err(error) => CallEnd {
            response: None,
            status: None,
            error: Some(error),
        },
    }
}

/// One worker's request: the HTTP body, and the same additions as typed fields.
struct Leg {
    headers: HeaderMap,
    body: Bytes,
    additions: Additions,
    on_closed: ClosedConnection,
}

impl Leg {
    fn new(
        dp_aware: bool,
        headers: HeaderMap,
        body: &Bytes,
        additions: &Additions,
        rank: Option<u32>,
        prefill_rank: Option<u32>,
        pd_closed: ClosedConnection,
    ) -> Self {
        let (headers, body) = with_dp_rank(dp_aware, headers, body, rank, prefill_rank);
        let routed_dp_rank = dp_aware.then_some(rank);
        let additions = Additions {
            routed_dp_rank,
            disagg_prefill_dp_rank: prefill_rank,
            ..additions.clone()
        };
        // A PD leg is never sent twice as is: a second receiver for the same
        // bootstrap room crashes the decode scheduler.
        let on_closed = match additions.bootstrap {
            Some(_) => pd_closed,
            None => ClosedConnection::Resend,
        };
        Self {
            headers,
            body,
            additions,
            on_closed,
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
        } else if let Some(prefill_body) =
            prefill_body.filter(|_| request.prefill_metadata.requested())
        {
            merge_prefill_metadata(request.prefill_metadata, &prefill_body, response).await
        } else {
            response
        }
    }

    fn status(response: &Response<Body>) -> u16 {
        response.status().as_u16()
    }

    fn client_span_attributes(worker: &Worker, path: &str) -> Vec<opentelemetry::KeyValue> {
        crate::server::spans::http_client_attributes(&worker.url, path)
    }

    fn record_call(span: &tracing::Span, end: CallEnd<'_, Response<Body>>) -> bool {
        let status = match (end.response, end.error) {
            (Some(response), _) => Some(response.status().as_u16()),
            (None, Some(error)) => error.upstream_status().map(|status| status.as_u16()),
            (None, None) => end.status,
        };
        if let Some(status) = status {
            crate::server::spans::set_client_response_status(span, status);
            if status >= 400 {
                return true;
            }
        }
        // A status of 400 and above shows the failure; otherwise the error
        // the call ended with names what went wrong.
        match end.error {
            Some(error) => {
                crate::server::spans::set_client_error(span, unshown_class(error));
                true
            }
            None => false,
        }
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
            leg.on_closed,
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

    fn hold_prefill(
        response: Response<Body>,
        mut task: PrefillTask<Self::Response>,
        streaming: bool,
    ) -> Response<Body> {
        // A buffered body is decode's whole answer, which needed the KV transfer.
        if !streaming {
            task.detach();
            return response;
        }
        response.map(|body| {
            Body::from_stream(HoldPrefill {
                body: body.into_data_stream(),
                task: Some(task),
                scanner: ErrorEventScanner::default(),
            })
        })
    }

    async fn prefill(
        self,
        proxy: Arc<Proxy>,
        worker: Arc<Worker>,
        path: &'static str,
        leg: Leg,
        engine_rid: Option<&str>,
    ) -> PrefillOutcome {
        let result = proxy
            .forward_json_to(
                &worker.url,
                worker.protocol(),
                leg.on_closed,
                &worker.breaker,
                path,
                &leg.headers,
                leg.body,
                engine_rid,
            )
            .await;
        prefill_outcome(result).await
    }
}

/// Buffer the decode body once when the caller requested prefill metadata.
async fn merge_prefill_metadata(
    metadata: PrefillMetadata,
    prefill_body: &[u8],
    response: Response<Body>,
) -> Response<Body> {
    if !response.status().is_success() {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let Ok(decode_body) = axum::body::to_bytes(body, usize::MAX).await else {
        let mut response = Response::new(Body::empty());
        *response.status_mut() = StatusCode::BAD_GATEWAY;
        return response;
    };
    let body = if let Some(merged) = metadata.merge(prefill_body, &decode_body) {
        parts.headers.remove(axum::http::header::CONTENT_LENGTH);
        Bytes::from(merged)
    } else {
        decode_body
    };
    Response::from_parts(parts, Body::from(body))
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

    fn client_span_attributes(worker: &Worker, _path: &str) -> Vec<opentelemetry::KeyValue> {
        let endpoint = worker
            .grpc_port()
            .map(|port| format!("http://{}:{port}", worker.bootstrap_host()));
        crate::server::spans::grpc_client_attributes(
            crate::server::grpc::GENERATE_ROUTE.trim_start_matches('/'),
            endpoint.as_deref(),
        )
    }

    fn record_call(span: &tracing::Span, end: CallEnd<'_, GrpcResponse>) -> bool {
        if let Some(ApiError::UpstreamGrpc(status)) = end.error {
            // The RPC itself failed: its status code is the call's.
            crate::server::spans::set_grpc_client_status(span, status.code());
            return true;
        }
        // The engine reports an error inside an RPC that completed, as the
        // status of the item it answered with.
        let item = match (end.response, end.error) {
            (Some(response), _) => Some(response.status.as_u16()),
            (None, Some(error)) => error.upstream_status().map(|status| status.as_u16()),
            (None, None) => end.status,
        };
        if let Some(status) = item {
            crate::server::spans::set_grpc_client_status(span, tonic::Code::Ok);
            if status >= 400 {
                crate::server::spans::set_client_error(span, status.to_string());
                return true;
            }
        }
        match end.error {
            Some(error) => {
                crate::server::spans::set_client_error(span, unshown_class(error));
                true
            }
            None => false,
        }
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

    fn hold_prefill(
        response: Self::Response,
        mut task: PrefillTask<Self::Response>,
        _streaming: bool,
    ) -> Self::Response {
        // `forward_grpc` returns on decode's first reply, which needed the KV transfer.
        task.detach();
        response
    }

    async fn prefill(
        self,
        proxy: Arc<Proxy>,
        worker: Arc<Worker>,
        _path: &'static str,
        leg: Leg,
        engine_rid: Option<&str>,
    ) -> PrefillOutcome<Self::Response> {
        let (headers, additions) = (&leg.headers, &leg.additions);
        let result = proxy
            .forward_grpc(
                &worker, &self.0, headers, additions, engine_rid, false, None, None, None, None,
                None,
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
                    return PrefillOutcome::Completed {
                        status: response.status.as_u16(),
                        body: None,
                    };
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
}

/// Rank and guard for the worker that computes the prompt; decode gets its KV
/// from prefill, so it is placed by load alone.
fn prompt_dp_rank(
    ctx: &AppContext,
    request: &PreparedRequest,
    headers: &HeaderMap,
    worker: &Worker,
    cold_prefill_dp_rank: Option<usize>,
    reserved_rank: Option<(u32, DpRankGuard)>,
) -> Option<(u32, DpRankGuard)> {
    if worker.dp_ranks() <= 1 {
        return None;
    }
    let model = &ctx.config.model;
    let sticky = model.sticky.as_ref().map(|c| c.header_name.as_str());
    let session = model
        .affinity
        .as_ref()
        .filter(|_| model.policy == PolicyKind::SessionAware)
        .map(|c| c.session_id_header.as_str());
    let key = [sticky, session]
        .into_iter()
        .flatten()
        .find_map(|name| nonempty_header(headers, name));
    let placement = match (key, &ctx.dp_rank_prefix_provider, &request.tokens) {
        (None, Some(provider), Some(tokens)) => {
            let mut placement =
                provider.rank_depths(&tokens.ids, &request.cache_namespace, &worker.url);
            if model.policy == PolicyKind::CacheAware {
                if let Some(affinity) = model.affinity.as_ref() {
                    placement.depths = filter_prefix_depths(
                        &placement.depths,
                        &placement.media_winners,
                        placement.query_blocks,
                        request.sequence_token_count as u64,
                        affinity,
                    );
                    if placement.depths.is_empty() {
                        placement.preferred = None;
                    }
                }
            }
            placement
        }
        _ => RankDepths::default(),
    };
    let cold_rank = cold_prefill_dp_rank
        .filter(|&r| {
            model.dp_rank_policy == DpRankPolicy::RoundRobin
                && key.is_none()
                && placement.query_blocks > 0
                && placement.depths.is_empty()
                && placement.media_winners.is_empty()
                && r < worker.dp_ranks() as usize
        })
        .map(|r| r as u32);
    let selected = if let Some(rank) = cold_rank {
        let guard = match reserved_rank {
            Some((reserved, guard)) if reserved == rank => guard,
            _ => rank_guard(ctx, worker, rank, model.dp_rank_policy),
        };
        Some((rank, guard))
    } else {
        drop(reserved_rank);
        let loads = fresh_rank_loads(ctx, worker, model.dp_rank_policy);
        select_and_guard_dp_rank(
            worker,
            key,
            &placement.depths,
            placement.preferred,
            loads.as_deref(),
            model.dp_rank_policy,
            request.input_token_count as u64,
        )
    };
    if let (Some((rank, _)), Some(provider), Some(tokens)) =
        (&selected, &ctx.dp_rank_prefix_provider, &request.tokens)
    {
        provider.record_rank(&tokens.ids, &request.cache_namespace, &worker.url, *rank);
    }
    selected
}

/// Resolve this replica's `(index, count)` coordinates for decode rank striping:
/// explicit `--replica-index`/`--replica-count` take precedence; otherwise fall
/// back to peer-discovered coordinates (`--kv-peer-selector`).
fn decode_replica_coordinates(ctx: &AppContext) -> Option<(usize, usize)> {
    if let Some((index, count)) = ctx
        .config
        .model
        .affinity
        .as_ref()
        .and_then(|a| a.replica_index.zip(a.replica_count))
    {
        return (index < count).then_some((index, count));
    }
    ctx.kv_index
        .as_deref()
        .and_then(|idx| idx.peers().position())
        .filter(|p| p.ordinal < p.count)
        .map(|p| (p.ordinal, p.count))
}

/// Allow for the publisher's one-second heartbeat, but never compare a partial set.
fn live_decode_rank(ctx: &AppContext, worker: &Worker, now: Instant) -> Option<u32> {
    let n = worker.dp_ranks() as usize;
    let rows = ctx.engine_reported_load.rank_loads(
        &worker.url,
        now,
        Some((n, Duration::from_millis(1500))),
    );
    // A complete set has at least two ranks, so the full scan always yields a rank.
    ctx.metrics
        .record_live_decode_rank(rows.as_ref().err().copied());
    let rows = rows.ok()?;

    // Full-scan every rank using a phase-locked, replica-staggered tie-break and
    // scale this replica's unreported dispatches by the replica count so
    // independent routers do not herd onto the same ZMQ minimum between updates.
    let (start, count) = match decode_replica_coordinates(ctx) {
        Some((index, count)) => {
            let sum_reqs: u64 = rows
                .iter()
                .map(|row| row.num_reqs)
                .fold(0u64, u64::wrapping_add);
            let start = (((sum_reqs % n as u64) as usize) + index.saturating_mul(n) / count) % n;
            (start, count)
        }
        None => (rand::random::<usize>() % n, 1),
    };
    let count_i64 = i64::try_from(count).unwrap_or(i64::MAX);

    (0..n)
        .map(|offset| &rows[(start + offset) % n])
        .min_by_key(|row| {
            let sent = i64::try_from(worker.dp_rank_dispatched_since(row.rank, row.at))
                .unwrap_or(i64::MAX);
            let done =
                i64::try_from(worker.dp_rank_completed_since(row.rank, row.at)).unwrap_or(i64::MAX);
            i64::try_from(row.num_reqs)
                .unwrap_or(i64::MAX)
                .saturating_add(sent.saturating_mul(count_i64))
                .saturating_sub(done)
        })
        .map(|row| row.rank)
}

/// Fresh per-rank engine load readings when `policy` is `least_tokens`.
/// `None` under any other policy, or while any rank lacks a fresh reading,
/// which makes the selector fall back to its in-flight count.
fn fresh_rank_loads(
    ctx: &AppContext,
    worker: &Worker,
    policy: DpRankPolicy,
) -> Option<Vec<crate::state::load_monitor::engine_reported_load::RankLoad>> {
    if policy != DpRankPolicy::LeastTokens || worker.dp_ranks() <= 1 {
        return None;
    }
    ctx.engine_reported_load
        .fresh_rank_loads(&worker.url, Instant::now())
}

/// Keep dispatch timestamps during transient fallback once the worker has
/// published or advertised load, while keeping unmonitored decode workers
/// lock-free.
fn rank_guard(ctx: &AppContext, worker: &Worker, rank: u32, policy: DpRankPolicy) -> DpRankGuard {
    if policy == DpRankPolicy::LeastTokens
        || (worker.mode() == WorkerMode::Decode
            && policy == DpRankPolicy::LeastInFlight
            && ctx.engine_reported_load.has_worker(&worker.url))
    {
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
    /// Succeeded, with the status it was answered with and its HTTP body.
    Completed { status: u16, body: Option<Bytes> },
    /// Its client-visible failure.
    Failed(Result<R, ApiError>),
}

/// Aborts the prefill task on drop unless detached once decode's response
/// proves it consumed the KV transfer.
struct PrefillTask<R>(Option<tokio::task::JoinHandle<PrefillOutcome<R>>>);

impl<R> PrefillTask<R> {
    fn handle_mut(&mut self) -> &mut tokio::task::JoinHandle<PrefillOutcome<R>> {
        self.0.as_mut().expect("prefill task already detached")
    }

    fn detach(&mut self) {
        self.0 = None;
    }
}

impl<R> Drop for PrefillTask<R> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// Decode's streamed 2xx body holding prefill's task. A stream may carry only an
/// error event, and native `/generate` sends its headers before bootstrap,
/// so only a first non-error line proves the KV transfer was consumed;
/// ending or dropping before one aborts prefill.
struct HoldPrefill<S> {
    body: S,
    task: Option<PrefillTask<Response<Body>>>,
    scanner: ErrorEventScanner,
}

impl<S: Stream<Item = Result<Bytes, axum::Error>> + Unpin> Stream for HoldPrefill<S> {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = std::task::ready!(self.body.poll_next_unpin(cx));
        let this = &mut *self;
        if let (Some(Ok(chunk)), true) = (&item, this.task.is_some()) {
            if chunk.is_error_event(&mut this.scanner) {
                // Decode gave up; its trailing `[DONE]` must not count as proof.
                this.task = None;
            } else if chunk.contains(&b'\n') {
                // Only a complete line is judged; a partial one may still be an error.
                if let Some(mut task) = this.task.take() {
                    task.detach();
                }
            }
        }
        Poll::Ready(item)
    }
}

/// Records `Cancelled` if a started prefill task is aborted before finishing.
struct CancelMetricOnDrop(Option<(Arc<MetricsRegistry>, String, String)>);

impl CancelMetricOnDrop {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for CancelMetricOnDrop {
    fn drop(&mut self) {
        if let Some((registry, worker_url, model)) = self.0.take() {
            registry.record_worker_request(
                &worker_url,
                &model,
                WorkerModeLabel::Prefill,
                RequestOutcome::Cancelled,
            );
        }
    }
}

/// Runs prefill alongside decode. Detached once decode returns 2xx so KV
/// transfer drains; aborted on decode failure or expiry. A prefill failure
/// also aborts decode's stream until its first token.
#[allow(clippy::too_many_arguments)]
fn spawn_prefill_request<T: Transport>(
    transport: T,
    ctx: &AppContext,
    metrics: &DispatchMetrics,
    prefill_worker: Arc<Worker>,
    path: &'static str,
    leg: Leg,
    engine_rid: Option<String>,
    load_guards: LoadGuards,
    bootstrap_room: u64,
    stream_abort: CancellationToken,
    slot: Option<DecodeSlot>,
    placement: Option<KimiPlacement>,
) -> tokio::task::JoinHandle<PrefillOutcome<T::Response>> {
    let proxy = Arc::clone(&ctx.proxy);
    let (registry, model) = (Arc::clone(&metrics.registry), metrics.model.clone());
    let streaming = metrics.streaming;
    let span = stage_span!("router.prefill", "client", 1);
    if !span.is_none() {
        for attribute in T::client_span_attributes(&prefill_worker, path) {
            span.set_attribute(attribute.key, attribute.value);
        }
        span.set_attribute(attr::WORKER_URL, prefill_worker.url.clone());
        span.set_attribute(attr::PD_BOOTSTRAP_ROOM, bootstrap_room.to_string());
    }
    tokio::spawn(
        async move {
            let _load_guards = load_guards;
            let mut cancel_metric = CancelMetricOnDrop(Some((
                Arc::clone(&registry),
                prefill_worker.url.clone(),
                model.clone(),
            )));
            let prefill = transport
                .prefill(
                    proxy,
                    Arc::clone(&prefill_worker),
                    path,
                    leg,
                    engine_rid.as_deref(),
                )
                .await;
            if let (
                Some(placement),
                PrefillOutcome::Completed {
                    body: Some(body), ..
                },
            ) = (placement, &prefill)
            {
                if !streaming || sse::has_done_event(body) {
                    placement.record();
                }
            }
            if let Some(slot) = &slot {
                slot.release();
            }
            let failure = match &prefill {
                PrefillOutcome::Completed { .. } => None,
                PrefillOutcome::Failed(failure) => Some(failure),
            };
            // The leg's own span records what the prefill answered with.
            let end = match &prefill {
                PrefillOutcome::Completed { status, .. } => CallEnd {
                    response: None,
                    status: Some(*status),
                    error: None,
                },
                PrefillOutcome::Failed(failure) => call_end(failure),
            };
            T::record_call(&tracing::Span::current(), end);
            let prefill_url = &prefill_worker.url;
            let outcome = failure.map_or(RequestOutcome::Success, dispatch_outcome::<T>);
            cancel_metric.disarm();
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
        }
        .instrument(span),
    )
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
                    return PrefillOutcome::Completed {
                        status: status.as_u16(),
                        body: Some(body),
                    }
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

/// Returns decode's response as soon as decode answers (or with
/// `wait_for_prefill` once prefill also finishes on 2xx), unless prefill fails
/// first. Non-2xx or transport failures from decode abort prefill immediately;
/// a 2xx hands prefill's task to the response, see `Transport::hold_prefill`.
async fn forward_pd<T: Transport>(
    mut task: PrefillTask<T::Response>,
    prefill: Arc<Worker>,
    decode: impl Future<Output = Result<T::Response, ApiError>>,
    wait_for_prefill: bool,
    streaming: bool,
) -> (Result<T::Response, ApiError>, Option<Blame>, Option<Bytes>) {
    // Set on decode's first poll, which is where `forward_to_response_worker`
    // begins and the request reaches the worker. Read from the same task, so
    // `Relaxed` needs no ordering beyond what the select already gives.
    let dispatched = AtomicBool::new(false);
    let decode = async {
        dispatched.store(true, Ordering::Relaxed);
        decode.await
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
            outcome = task.handle_mut() => {
                task.detach();
                return match outcome {
                    Ok(PrefillOutcome::Completed { body, .. }) => match held {
                        Some(response) => (response, None, body),
                        None => (decode.await, None, body),
                    },
                    Ok(PrefillOutcome::Failed(failure)) => (failure, blame(prefill), None),
                    Err(_) => (Err(ApiError::PrefillFailed { status: None }), blame(prefill), None),
                };
            }
            response = &mut decode, if held.is_none() => {
                if !matches!(dispatch_outcome::<T>(&response), RequestOutcome::Success) {
                    // Dropping `task` without detaching aborts prefill.
                    return (response, None, None);
                }
                if !wait_for_prefill {
                    let response =
                        response.map(|response| T::hold_prefill(response, task, streaming));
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
    on_closed: ClosedConnection,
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
                on_closed,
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
                on_closed,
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
    /// The request's root span, which gets the time to the first token.
    request_span: tracing::Span,
}

impl DispatchMetrics {
    fn new(
        ctx: &AppContext,
        request: &PreparedRequest,
        response_worker: &Worker,
        request_started_at: Instant,
        duration: &Arc<RequestDurationGuard>,
        request_span: &tracing::Span,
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
            request_span: request_span.clone(),
        }
    }

    // TTFT uses the first successful stream chunk, measured from request arrival.
    fn first_byte_callback(&self) -> Box<dyn FnOnce() + Send + 'static> {
        let metrics = Arc::clone(&self.registry);
        let model = self.model.clone();
        let request_started_at = self.request_started_at;
        let request_span = self.request_span.clone();
        Box::new(move || {
            crate::server::spans::record_time_to_first_token(&request_span, request_started_at);
            metrics.observe_ttft(&model, request_started_at.elapsed().as_secs_f64())
        })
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
        let request_span = self.request_span.clone();
        Box::new(move |end| {
            if end.reason == StreamEndReason::Expired {
                metrics.record_stale_request(StaleRequestOutcome::Expired);
            }
            let outcome = classify_stream_end(end);
            crate::server::spans::set_stream_outcome(&request_span, outcome.as_str());
            metrics.record_stream_outcome(&response_worker_url, &model, outcome);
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
    use crate::server::spans::tests::{attribute, otel_subscriber};
    use crate::state::load_monitor::engine_reported_load::LoadStat;
    use crate::workers::worker::EngineProfile;
    use axum::http::StatusCode;
    use opentelemetry::trace::Status;

    fn worker(mode: WorkerMode, prefill_answers_alone: bool, dp_ranks: u32) -> Worker {
        let spec = WorkerSpec {
            id: WorkerId("p".into()),
            url: "http://p:30000".into(),
            mode,
            model_ids: vec![ModelId("m".into())],
            ..Default::default()
        };
        let profile = EngineProfile {
            prefill_answers_alone,
            dp_ranks,
            ..EngineProfile::from(crate::workers::WireProtocol::default())
        };
        Worker::with_cb_config(spec, None, profile)
    }

    fn decode_load(waiting: u64) -> LoadStat {
        LoadStat {
            num_running_reqs: 1,
            num_waiting_reqs: waiting,
            num_tokens: 0,
            max_total_num_tokens: 100,
            native_cache: None,
            telemetry: None,
        }
    }

    #[test]
    fn cold_prefill_rank_preserves_warm_turns_and_defers_to_existing_placement() {
        use crate::state::kv_events::{
            compute_block_hashes, HashTree, KvWorkerId, RadixTreePrefixProvider,
        };
        let w = worker(WorkerMode::Prefill, false, 4);
        let mut ctx = AppContext::stub();
        let tree = Arc::new(HashTree::new());
        ctx.block_size_oracle.try_set(1).unwrap();
        ctx.dp_rank_prefix_provider = Some(RadixTreePrefixProvider::new(
            tree.clone(),
            ctx.block_size_oracle.clone(),
        ));
        ctx.config.model.dp_aware = true;
        ctx.config.model.dp_rank_policy = DpRankPolicy::RoundRobin;
        ctx.config.model.policy = PolicyKind::CacheAware;
        ctx.config.model.affinity = Some(crate::config::AffinityConfig {
            session_id_header: "x-session".into(),
            cache_affinity_min_matched_tokens: Some(1),
            ..Default::default()
        });
        let mut request = PreparedRequest::test_generate(Some(1));
        request.tokens = Some(crate::tokenizer::prompt::RequestTokens {
            ids: vec![1, 2, 3, 4],
            untagged_len: 4,
            rendered_from_chat: false,
        });
        let rank = |ctx: &AppContext, headers: &HeaderMap, hint| {
            prompt_dp_rank(ctx, &request, headers, &w, hint, None).map(|(r, _)| r)
        };
        let none = HeaderMap::new();
        let start = w.next_dp_rank_turn();
        assert_eq!(rank(&ctx, &none, Some(2)), Some(2));
        assert_eq!(w.next_dp_rank_turn(), start.wrapping_add(1));
        assert_eq!(
            rank(&ctx, &none, Some(4)),
            Some((start.wrapping_add(2) % 4) as u32)
        );
        ctx.config.model.policy = PolicyKind::SessionAware;
        let mut keyed = HeaderMap::new();
        keyed.insert("x-session", "existing".parse().unwrap());
        let pinned = rank(&ctx, &keyed, None).unwrap();
        let other = (pinned as usize + 1) % 4;
        assert_eq!(rank(&ctx, &keyed, Some(other)), Some(pinned));
        ctx.config.model.policy = PolicyKind::CacheAware;
        let _guard = w.dp_rank_guard(2);
        for policy in [DpRankPolicy::LeastInFlight, DpRankPolicy::LeastTokens] {
            ctx.config.model.dp_rank_policy = policy;
            assert_ne!(rank(&ctx, &none, Some(2)), Some(2));
        }
        ctx.config.model.dp_rank_policy = DpRankPolicy::RoundRobin;
        let hashes = compute_block_hashes(&[1, 2, 3, 4], 1);
        tree.insert(&KvWorkerId::new(w.url.clone(), 3), None, &hashes);
        assert_eq!(rank(&ctx, &none, Some(2)), Some(3));
    }

    #[test]
    fn live_decode_rank_requires_complete_heartbeat_fresh_load() {
        let ctx = AppContext::stub();
        let w = worker(WorkerMode::Decode, false, 32);
        let table = &ctx.engine_reported_load;
        let now = Instant::now();
        let at = now - Duration::from_millis(900);
        assert_eq!(
            live_decode_rank(&ctx, &worker(WorkerMode::Decode, false, 1), now),
            None
        );
        assert_eq!(live_decode_rank(&ctx, &w, now), None);
        for rank in 0..32 {
            table.mark_expected_rank(&w.url, rank);
        }
        assert_eq!(live_decode_rank(&ctx, &w, now), None);
        for rank in 0..31 {
            table.set(&w.url, rank, decode_load(u64::from(rank < 7)), at);
        }
        // Incomplete wins over stale when a required rank is missing.
        assert_eq!(
            live_decode_rank(&ctx, &w, now + Duration::from_secs(5)),
            None
        );
        assert_eq!(live_decode_rank(&ctx, &w, now), None);
        table.set(&w.url, 31, decode_load(0), at);
        // Every sample of eight distinct ranks includes at least one without a queue.
        for _ in 0..32 {
            assert!(matches!(live_decode_rank(&ctx, &w, now), Some(7..=31)));
        }
        for ms in [1501, 5000, 5001, 1500] {
            table.set(&w.url, 31, decode_load(0), now - Duration::from_millis(ms));
            assert_eq!(live_decode_rank(&ctx, &w, now).is_some(), ms == 1500);
            assert_eq!(table.fresh_rank_loads(&w.url, now).is_some(), ms <= 5000);
        }
        table.forget_worker(&w.url);
        table.set(&w.url, 1, decode_load(0), now);
        assert_eq!(live_decode_rank(&ctx, &w, now), None);
        for rank in 2..=32 {
            table.set(&w.url, rank, decode_load(0), now);
        }
        assert_eq!(live_decode_rank(&ctx, &w, now), None);
        assert_eq!(table.fresh_rank_loads(&w.url, now).unwrap()[0].rank, 1);
        let metrics = ctx.metrics.render();
        let outcomes: Vec<_> = metrics
            .lines()
            .filter_map(|line| line.strip_prefix("sgl_router_live_decode_rank_total"))
            .collect();
        assert_eq!(
            outcomes,
            [
                r#"{outcome="fallback_single_rank"} 1"#,
                r#"{outcome="fallback_no_load"} 2"#,
                r#"{outcome="fallback_incomplete_ranks"} 4"#,
                r#"{outcome="fallback_stale_ttl"} 3"#,
                r#"{outcome="hit"} 33"#,
            ]
        );
    }

    #[test]
    fn live_decode_rank_counts_only_recent_unreported_dispatches() {
        let ctx = AppContext::stub();
        let w = worker(WorkerMode::Decode, false, 2);
        let table = &ctx.engine_reported_load;
        let at = Instant::now() - Duration::from_millis(600);
        // Without any advertised or reported load, rank_guard stays lock-free.
        let unmonitored = rank_guard(&ctx, &w, 0, DpRankPolicy::LeastInFlight);
        assert_eq!(w.dp_rank_dispatched_since(0, at), 0);
        drop(unmonitored);
        table.mark_expected_rank(&w.url, 0);
        table.mark_expected_rank(&w.url, 1);
        let guards = [0, 0].map(|r| rank_guard(&ctx, &w, r, DpRankPolicy::LeastInFlight));
        let now = Instant::now();
        table.set(&w.url, 0, decode_load(0), at);
        assert_eq!(
            live_decode_rank(&ctx, &worker(WorkerMode::Decode, false, 1), now),
            None
        );
        table.set(&w.url, 1, decode_load(1), at);
        assert_eq!(live_decode_rank(&ctx, &w, now), Some(1));
        // Unreported dispatches stay counted across the full 1,500 ms freshness window
        // until a newer snapshot supersedes them.
        let later = now + Duration::from_millis(800);
        assert_eq!(live_decode_rank(&ctx, &w, later), Some(1));
        let next = now + Duration::from_millis(1);
        table.set(&w.url, 0, decode_load(0), next);
        assert_eq!(live_decode_rank(&ctx, &w, next), Some(0));
        drop(guards);
        assert_eq!(w.dp_rank_dispatched_since(0, at), 0);
        assert_eq!(w.dp_rank_completed_since(0, at), 0);
    }

    #[tokio::test]
    async fn live_decode_rank_full_scan_scales_by_replica_count_and_staggers_ties() {
        use crate::state::kv_events::KvEventIndex;

        let make_ctx = |replica: Option<(usize, usize)>| {
            let mut ctx = AppContext::stub();
            if let Some((index, count)) = replica {
                ctx.config.model.affinity = Some(crate::config::AffinityConfig {
                    replica_index: Some(index),
                    replica_count: Some(count),
                    ..Default::default()
                });
            }
            ctx
        };

        // 1. Uniform snapshot across 32 ranks: 3 replicas pick disjoint staggered ranks
        // shifted by `sum_num_reqs % 32`.
        let w = worker(WorkerMode::Decode, false, 32);
        let pre_ctx = make_ctx(Some((0, 3)));
        pre_ctx.engine_reported_load.mark_expected_rank(&w.url, 12);
        let pre_guard = rank_guard(&pre_ctx, &w, 12, DpRankPolicy::LeastInFlight);
        std::thread::sleep(Duration::from_millis(5));
        let at = Instant::now();
        let now = at + Duration::from_millis(10);

        let picks: Vec<_> = (0..3)
            .map(|index| {
                let ctx = make_ctx(Some((index, 3)));
                for rank in 0..32 {
                    ctx.engine_reported_load
                        .set(&w.url, rank, decode_load(29), at);
                }
                live_decode_rank(&ctx, &w, now)
            })
            .collect();
        // sum_num_reqs = 32 * 30 = 960 (0 mod 32) -> offsets 0, 10, 21.
        assert_eq!(picks, vec![Some(0), Some(10), Some(21)]);

        // Raising one rank by +1 shifts the phase-locked rotation by +1 across all replicas.
        let shifted: Vec<_> = (0..3)
            .map(|index| {
                let ctx = make_ctx(Some((index, 3)));
                for rank in 0..32 {
                    let waiting = if rank == 5 { 30 } else { 29 };
                    ctx.engine_reported_load
                        .set(&w.url, rank, decode_load(waiting), at);
                }
                live_decode_rank(&ctx, &w, now)
            })
            .collect();
        assert_eq!(shifted, vec![Some(1), Some(11), Some(22)]);

        // Priority 2: peer-discovered coordinates match explicit replica coordinates.
        let mut peer_ctx = make_ctx(None);
        let index = KvEventIndex::new();
        index.peers().seed_static_at(
            vec![
                "http://127.0.0.1:9000".into(),
                "http://127.0.0.1:9002".into(),
            ],
            "127.0.0.1",
            9001,
        );
        peer_ctx.kv_index = index.snapshot_source();
        for rank in 0..32 {
            peer_ctx
                .engine_reported_load
                .set(&w.url, rank, decode_load(29), at);
        }
        assert_eq!(live_decode_rank(&peer_ctx, &w, now), Some(10));

        // 2. Scaling unreported dispatches by replica_count prevents herding on a -2 rank:
        // rank 5 starts at 28 vs 30; after 1 local dispatch its score is 28 + 3*1 = 31 > 30.
        let ctx = make_ctx(Some((0, 3)));
        for rank in 0..32 {
            let waiting = if rank == 5 { 27 } else { 29 };
            ctx.engine_reported_load
                .set(&w.url, rank, decode_load(waiting), at);
        }
        assert_eq!(live_decode_rank(&ctx, &w, now), Some(5));
        let _post_guard = rank_guard(&ctx, &w, 5, DpRankPolicy::LeastInFlight);
        assert_ne!(live_decode_rank(&ctx, &w, Instant::now()), Some(5));

        // 3. Releasing a pre-existing guard after `at` decrements rank 12's score (30 - 1 = 29)
        // so it is preferred immediately.
        for rank in 0..32 {
            ctx.engine_reported_load
                .set(&w.url, rank, decode_load(29), at);
        }
        std::thread::sleep(Duration::from_millis(5));
        drop(pre_guard);
        assert_eq!(w.dp_rank_completed_since(12, at), 1);
        assert_eq!(live_decode_rank(&ctx, &w, Instant::now()), Some(12));
    }

    /// Skipping decode needs the operator's flag and a prefill engine that
    /// reports it can answer alone; an older engine keeps prefill and decode.
    #[test]
    fn prefill_answers_alone_needs_the_flag_and_the_engine() {
        let mut ctx = AppContext::stub();
        let mut request = PreparedRequest::test_generate(Some(1));
        let capable = worker(WorkerMode::Prefill, true, 1);
        assert!(!prefill_answers_alone(&ctx, &request, &capable));

        ctx.config.proxy.one_token_on_prefill_only = true;
        assert!(prefill_answers_alone(&ctx, &request, &capable));
        assert!(!prefill_answers_alone(
            &ctx,
            &request,
            &worker(WorkerMode::Prefill, false, 1)
        ));
        assert!(!prefill_answers_alone(
            &ctx,
            &request,
            &worker(WorkerMode::Plain, true, 1)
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
                tokio::time::sleep(Duration::from_millis(50)).await;
                finished.store(true, Ordering::SeqCst);
                PrefillOutcome::Completed {
                    status: 200,
                    body: Some(Bytes::from_static(b"p")),
                }
            });
            let decode = async { Ok(Response::new(Body::empty())) };
            let (response, blame, body) = forward_pd::<Http>(
                PrefillTask(Some(task)),
                Arc::clone(&prefill),
                decode,
                wait,
                false,
            )
            .await;
            assert!(response.is_ok() && blame.is_none());
            assert_eq!(done.load(Ordering::SeqCst), wait);
            assert_eq!(body, wait.then(|| Bytes::from_static(b"p")));
        }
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
            PrefillOutcome::Completed { .. }
        ));
    }

    /// What a call that ended with `error` left on its client span: the class
    /// of the failure the span records, whether the span is an error, and
    /// whether the span shows that the call failed.
    fn recorded<T: Transport>(error: ApiError) -> (Option<String>, bool, bool) {
        let (_guard, _lock, provider, exported) = otel_subscriber();
        let span = tracing::info_span!("router.dispatch");
        let failed = T::record_call(&span, call_end(&Err(error)));
        drop(span);
        provider.force_flush().unwrap();
        let spans = exported.spans();
        assert_eq!(spans.len(), 1, "one span per call");
        (
            attribute(&spans[0], "error.type").map(|class| class.as_str().into_owned()),
            matches!(spans[0].status, Status::Error { .. }),
            failed,
        )
    }

    /// A call the transport refused to send never reached the worker: it is
    /// not a call the worker never answered.
    #[test]
    fn a_call_that_was_never_sent_is_not_a_call_without_an_answer() {
        for error in [
            ApiError::BreakerOpen {
                worker: "http://w1".into(),
            },
            ApiError::WorkerMisconfigured {
                worker: "http://w1".into(),
                source: anyhow::Error::msg("not a URL"),
            },
        ] {
            let (class, is_error, failed) = recorded::<Http>(error);
            assert_eq!(class.as_deref(), Some("not_sent"));
            assert!(is_error && failed, "the call failed");
        }
    }

    /// A call the router sent and the worker never answered stays what it was.
    #[test]
    fn a_call_that_was_never_answered_is_classified_as_no_response() {
        let (class, is_error, failed) = recorded::<Http>(ApiError::UpstreamClosed {
            worker: reqwest::Url::parse("http://w1").unwrap(),
        });
        assert_eq!(class.as_deref(), Some("no_response"));
        assert!(is_error && failed, "the call failed");
    }

    /// A worker that answered and then dropped the body failed the call,
    /// whatever status it answered with.
    #[test]
    fn a_call_whose_body_never_completed_is_a_failed_call() {
        let (class, is_error, failed) = recorded::<Http>(ApiError::UpstreamStatus {
            status: StatusCode::OK,
        });
        assert_eq!(class.as_deref(), Some("upstream_body_incomplete"));
        assert!(is_error && failed, "the call failed");
    }

    /// A prefill leg that failed after answering 2xx failed, though the status
    /// it answered with does not show it.
    #[test]
    fn a_prefill_failure_after_a_2xx_answer_is_a_failed_call() {
        let (class, is_error, failed) = recorded::<Http>(ApiError::PrefillFailed {
            status: Some(StatusCode::OK),
        });
        assert_eq!(class.as_deref(), Some("prefill_failed"));
        assert!(is_error && failed, "the call failed");
    }

    /// The same class over gRPC.
    #[test]
    fn a_grpc_call_that_was_never_sent_is_not_a_call_without_an_answer() {
        let (class, is_error, failed) = recorded::<Grpc>(ApiError::BreakerOpen {
            worker: "http://w1".into(),
        });
        assert_eq!(class.as_deref(), Some("not_sent"));
        assert!(is_error && failed, "the call failed");
    }
}
