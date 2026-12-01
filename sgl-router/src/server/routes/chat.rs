// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

mod backend_queue;
mod forward;
mod openai;
mod preparation;
mod reorg;

pub(super) use preparation::enforce_minimax_m31_thinking;
pub use preparation::Preprocessor;

use crate::buckets_reorg::BucketResolver;
use crate::config::{SessionAffinityMode, DEFAULT_MIN_LOAD_CHOICES};
use crate::discovery::{ModelId, WorkerId, WorkerMode};
use crate::off_worker;
use crate::policies::registry::{PdPoolResolver, PdResolveError};
use crate::policies::selection::{
    select_decode_peer, select_prefill_worker, DecodeSelectionInputs, PrefillSelectionInputs,
};
use crate::policies::{Policy, PrefixLookupResult};
use crate::proxy::grpc::{GrpcResponse, RoutingView};
use crate::server::app_context::{AppContext, ChatRouting};
use crate::server::error::ApiError;
use crate::server::metrics::{PolicySelectionFailureReason, RequestLogContext};
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadSnapshot;
use crate::workers::Worker;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, Response};
use bytes::Bytes;
use forward::{forward_request, forward_request_grpc, RequestDurationGuard, SelectedWorkers};
use preparation::{
    parse_embedding_request, parse_routing_fields, PreparedRequest, CHAT_PATH, CLASSIFY_PATH,
    COMPLETIONS_PATH, EMBEDDINGS_PATH, GENERATE_PATH, RERANK_PATH,
};
use sglang_api_types::api::v1::{token_ids_or_list, GenerateRequest, TokenIds, TokenIdsOrList};
use sglang_processor::openai::OpenAiSettings;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

const X_SGL_TTFT_SLO_MS: HeaderName = HeaderName::from_static("x-sgl-ttft-slo-ms");
const X_SGL_TPS_SLO: HeaderName = HeaderName::from_static("x-sgl-tps-slo");

/// Default cap on a buffered inference request body, including base64
/// multimodal inputs (32 MiB). [`SGLANG_ROUTER_MAX_BODY_BYTES`] overrides it;
/// [`max_chat_body_bytes`] is the value actually enforced.
pub const MAX_CHAT_BODY_BYTES: usize = 32 << 20;

/// Env var that overrides [`MAX_CHAT_BODY_BYTES`]: a positive decimal byte
/// count. A deployment that accepts larger multimodal requests (several base64
/// images or audio clips) raises it without rebuilding the router.
pub const SGLANG_ROUTER_MAX_BODY_BYTES: &str = "SGLANG_ROUTER_MAX_BODY_BYTES";

/// The request-body cap every inference route enforces, through the
/// `DefaultBodyLimit` layer in app.rs (413 past it). Read from
/// [`SGLANG_ROUTER_MAX_BODY_BYTES`] once, on first use (`build_router` at
/// startup), and logged then; an unset or empty variable gives
/// [`MAX_CHAT_BODY_BYTES`], and an unparsable or zero value gives the same
/// default with a WARN rather than failing startup. The value is bytes: `256`
/// is a 256-byte cap, not 256 MiB.
pub fn max_chat_body_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = std::env::var_os(SGLANG_ROUTER_MAX_BODY_BYTES);
        let (bytes, source) = resolve_max_body_bytes(raw.as_deref());
        match source {
            BodyCapSource::Default | BodyCapSource::Env => tracing::info!(
                max_body_bytes = bytes,
                source = if source == BodyCapSource::Env {
                    SGLANG_ROUTER_MAX_BODY_BYTES
                } else {
                    "default"
                },
                "request body cap"
            ),
            BodyCapSource::Invalid(reason) => tracing::warn!(
                value = ?raw,
                reason,
                max_body_bytes = bytes,
                "ignoring {SGLANG_ROUTER_MAX_BODY_BYTES}; using the default request body cap"
            ),
        }
        bytes
    })
}

/// Where the resolved request-body cap came from.
#[derive(Debug, PartialEq)]
enum BodyCapSource {
    Default,
    Env,
    /// The variable was set but unusable; the default applies.
    Invalid(String),
}

/// Resolve a raw [`SGLANG_ROUTER_MAX_BODY_BYTES`] value to the cap. Unset,
/// empty or whitespace-only gives the default. A positive decimal integer
/// (surrounding whitespace allowed, no unit suffix) is the cap. Anything else,
/// zero, overflow and non-UTF-8 included, gives the default and the reason.
fn resolve_max_body_bytes(raw: Option<&std::ffi::OsStr>) -> (usize, BodyCapSource) {
    let Some(raw) = raw else {
        return (MAX_CHAT_BODY_BYTES, BodyCapSource::Default);
    };
    let invalid = |reason: String| (MAX_CHAT_BODY_BYTES, BodyCapSource::Invalid(reason));
    let Some(raw) = raw.to_str() else {
        return invalid("not valid UTF-8".to_string());
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return (MAX_CHAT_BODY_BYTES, BodyCapSource::Default);
    }
    match raw.parse::<usize>() {
        Ok(0) => invalid("must be greater than zero".to_string()),
        Ok(bytes) => (bytes, BodyCapSource::Env),
        Err(e) => invalid(format!("not a byte count: {e}")),
    }
}

/// An inference route. HTTP and gRPC calls prepare and select for it alike.
#[derive(Clone, Copy)]
pub enum Endpoint {
    Chat,
    Completions,
    Generate,
    Embeddings,
    Classify,
    Rerank,
}

/// Validate, select workers, and forward a chat-completions request.
pub async fn chat_completions(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Chat, headers, body).await
}

/// OpenAI `/v1/completions`, forwarded to the engine's with the same request and response.
pub async fn completions(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Completions, headers, body).await
}

/// SGLang's native `/generate`: same request and response schema as the engine.
/// The body names no model, so it goes to the one this router serves.
pub async fn generate(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Generate, headers, body).await
}

/// OpenAI `/v1/embeddings`, forwarded to the engine's with the same request and response.
pub async fn embeddings(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Embeddings, headers, body).await
}

/// SGLang's `/v1/classify`, which takes the same `input` as embeddings.
pub async fn classify(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Classify, headers, body).await
}

/// SGLang's `/v1/rerank`, forwarded as sent to the model this router serves.
pub async fn rerank(
    State(ctx): State<Arc<AppContext>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    serve_http(ctx, Endpoint::Rerank, headers, body).await
}

async fn serve_http(
    ctx: Arc<AppContext>,
    endpoint: Endpoint,
    mut headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    let start = Instant::now();
    if ctx.backend_capacity.is_some() {
        return Box::pin(serve_http_backend(ctx, endpoint, headers, body, start)).await;
    }
    let permit = queue_admit(&ctx, &mut headers, body.len(), start).await?;
    let (request, routing) = prepare(&ctx, endpoint, &headers, body).await?;
    let response = routing
        .dispatch(&ctx, request, headers, start, None)
        .await?;
    Ok(match permit {
        Some(permit) => response.map(|body| crate::server::response_guard::body(body, permit)),
        None => response,
    })
}

async fn serve_http_backend(
    ctx: Arc<AppContext>,
    endpoint: Endpoint,
    mut headers: HeaderMap,
    body: Bytes,
    start: Instant,
) -> Result<Response<Body>, ApiError> {
    let (tenant, weight) = queue_hint(&ctx, &mut headers)?;
    let body_bytes = body.len();
    let (request, routing) = prepare(&ctx, endpoint, &headers, body).await?;
    let (permit, selected) = {
        let routing = &routing;
        let request = &request;
        let headers = &headers;
        let context = &ctx;
        backend_queue::admit_and_select(
            context,
            &request.model,
            tenant.as_deref(),
            weight,
            body_bytes,
            start,
            move |excluded| async move {
                routing
                    .select_workers(context, request, headers, &excluded)
                    .await
            },
        )
        .await?
    };
    let response = routing
        .dispatch(&ctx, request, headers, start, Some(selected))
        .await?;
    Ok(response.map(|body| crate::server::response_guard::body(body, permit)))
}

/// Route one native Generate request without converting it through JSON.
pub async fn route_generate(
    ctx: &AppContext,
    mut request: GenerateRequest,
    mut headers: HeaderMap,
) -> (Result<GrpcResponse, ApiError>, Option<RequestLogContext>) {
    let start = Instant::now();
    let hint = if ctx.backend_capacity.is_some() {
        match queue_hint(ctx, &mut headers) {
            Ok(hint) => hint,
            Err(error) => return (Err(error), None),
        }
    } else {
        (None, 1)
    };
    let body_bytes = if ctx.weighted_queue.is_some() {
        prost::Message::encoded_len(&request)
    } else {
        0
    };
    let permit = match if ctx.backend_capacity.is_none() {
        queue_admit(ctx, &mut headers, body_bytes, start).await
    } else {
        Ok(None)
    } {
        Ok(permit) => permit,
        Err(error) => return (Err(error), None),
    };
    let prepared = (|| {
        let model = ModelId(ctx.config.model.id.clone());
        let routing = ModelRouting::lookup(ctx, &model)?;
        let view = RoutingView::try_from(&request)?;
        let prepared = ctx.preprocessor.typed(model, &view)?;
        if view.text.is_some()
            && !ctx.config.model.disable_input_ids_forwarding
            && request.return_text_in_logprobs != Some(true)
            && request.image_data.is_none()
            && request.video_data.is_none()
            && request.audio_data.is_none()
        {
            if let Some(tokens) = &prepared.tokens {
                request.input_ids = Some(TokenIdsOrList {
                    value: Some(token_ids_or_list::Value::One(TokenIds {
                        ids: tokens.ids.iter().copied().map(i64::from).collect(),
                    })),
                });
                request.text = None;
            }
        }
        Ok::<_, ApiError>((prepared, routing))
    })();
    match prepared {
        Ok((mut prepared, routing)) => {
            let (permit, selected) = if ctx.backend_capacity.is_some() {
                let selected = {
                    let prepared = &prepared;
                    let routing = &routing;
                    let headers = &headers;
                    backend_queue::admit_and_select(
                        ctx,
                        &prepared.model,
                        hint.0.as_deref(),
                        hint.1,
                        body_bytes,
                        start,
                        move |excluded| async move {
                            routing
                                .select_workers(ctx, prepared, headers, &excluded)
                                .await
                        },
                    )
                    .await
                };
                match selected {
                    Ok((permit, workers)) => (Some(permit), Some(workers)),
                    Err(error) => return (Err(error), None),
                }
            } else {
                (permit, None)
            };
            let (result, log) = forward_request_grpc(
                request,
                ctx,
                &mut prepared,
                &routing,
                headers,
                start,
                selected,
            )
            .await;
            let result = result.map(|mut response| {
                if let Some(permit) = permit {
                    response.replies = Box::pin(crate::server::response_guard::Guarded::new(
                        response.replies,
                        permit,
                    ));
                }
                response
            });
            (result, log)
        }
        Err(error) => (Err(error), None),
    }
}

/// Consume the trusted gateway's scheduling header only when admission is enabled.
async fn queue_admit(
    ctx: &AppContext,
    headers: &mut HeaderMap,
    body_bytes: usize,
    start: Instant,
) -> Result<Option<crate::server::weighted_queue::QueuePermit>, ApiError> {
    let Some(queue) = &ctx.weighted_queue else {
        return Ok(None);
    };
    let (tenant, weight) = queue_hint(ctx, headers)?;
    let budget = ctx.request_budget();
    let deadline = start
        .checked_add(budget)
        .map(tokio::time::Instant::from_std)
        .ok_or(crate::server::weighted_queue::QueueError::Timeout)?;
    Ok(Some(
        queue
            .acquire_for(tenant.as_deref(), weight, body_bytes, deadline)
            .await?,
    ))
}

fn queue_hint(ctx: &AppContext, headers: &mut HeaderMap) -> Result<(Option<String>, u8), ApiError> {
    use crate::server::weighted_queue::{QueueError, QueueMode};
    let mut values = headers.get_all("x-sgl-request-weight").iter();
    let weight = match values.next() {
        None => 1,
        Some(value) => {
            let value = value.as_bytes();
            if values.next().is_some() || value.is_empty() || !value.iter().all(u8::is_ascii_digit)
            {
                return Err(QueueError::InvalidWeight.into());
            }
            let weight = std::str::from_utf8(value)
                .ok()
                .and_then(|s| s.parse::<u8>().ok())
                .filter(|weight| (1..=100).contains(weight))
                .ok_or(QueueError::InvalidWeight)?;
            weight
        }
    };
    let tenant = if ctx
        .weighted_queue
        .as_ref()
        .is_some_and(|queue| queue.mode() == QueueMode::Tenant)
    {
        let mut ids = headers.get_all("x-sgl-tenant-id").iter();
        let id = ids.next().ok_or(QueueError::InvalidTenant)?.as_bytes();
        if ids.next().is_some()
            || id.is_empty()
            || id.len() > 128
            || !id.iter().all(u8::is_ascii_graphic)
        {
            return Err(QueueError::InvalidTenant.into());
        }
        Some(
            std::str::from_utf8(id)
                .map_err(|_| QueueError::InvalidTenant)?
                .to_owned(),
        )
    } else {
        None
    };
    headers.remove("x-sgl-request-weight");
    headers.remove("x-sgl-tenant-id");
    Ok((tenant, weight))
}

impl Endpoint {
    fn path(self) -> &'static str {
        match self {
            Endpoint::Chat => CHAT_PATH,
            Endpoint::Completions => COMPLETIONS_PATH,
            Endpoint::Generate => GENERATE_PATH,
            Endpoint::Embeddings => EMBEDDINGS_PATH,
            Endpoint::Classify => CLASSIFY_PATH,
            Endpoint::Rerank => RERANK_PATH,
        }
    }
}

/// Validate the body and resolve its routing policy, as `endpoint` does over HTTP.
/// Render and tokenize leave the async worker on their own. Parsing and
/// rebuilding a large body is CPU work too, so for a large body the whole step
/// runs through [`off_worker::run_for_body`].
async fn prepare<'a>(
    ctx: &'a AppContext,
    endpoint: Endpoint,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(PreparedRequest, ModelRouting<'a>), ApiError> {
    off_worker::run_for_body(body.len(), || prepare_now(ctx, endpoint, headers, body))
}

fn prepare_now<'a>(
    ctx: &'a AppContext,
    endpoint: Endpoint,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<(PreparedRequest, ModelRouting<'a>), ApiError> {
    // One model is served, so any `model` name routes to it; the engine still
    // reads the name the body carries, with any `:adapter` suffix.
    let model = ModelId(ctx.config.model.id.clone());
    let routing = ModelRouting::lookup(ctx, &model)?;
    let request = match endpoint {
        Endpoint::Chat | Endpoint::Completions => {
            let mut fields = parse_routing_fields(&body)?;
            let sent = fields.model.take();
            let sent =
                ModelId(sent.ok_or_else(|| ApiError::BadRequest("missing `model` field".into()))?);
            let (_, body) = canonicalize_model_alias(ctx, sent, body)?;
            let needs_tokens =
                routing.needs_request_tokens(ctx) || ctx.bucket_selector.is_enabled();
            let path = if matches!(endpoint, Endpoint::Chat) {
                CHAT_PATH
            } else {
                COMPLETIONS_PATH
            };
            ctx.preprocessor.openai(
                model_openai_settings(ctx, &model).as_deref(),
                path,
                model,
                fields,
                headers,
                body,
                needs_tokens,
            )?
        }
        Endpoint::Generate => ctx.preprocessor.generate(model, body)?,
        Endpoint::Embeddings | Endpoint::Classify => {
            let path = endpoint.path();
            let (sent, mut value) = parse_embedding_request(&body)?;
            let (sent, body) = canonicalize_model_alias(ctx, sent, body)?;
            value["model"] = sent.0.into();
            require_plain_workers(ctx, &model, path)?;
            ctx.preprocessor.embeddings(path, model, body, value)?
        }
        Endpoint::Rerank => {
            require_plain_workers(ctx, &model, RERANK_PATH)?;
            PreparedRequest::rerank(model, body)?
        }
    };
    Ok((request, routing))
}

/// Resolve aliases before either lowering or forwarding. The engine only knows
/// its served name, so an unchanged URI alias would be parsed as a LoRA request.
fn canonicalize_model_alias(
    ctx: &AppContext,
    model: ModelId,
    body: Bytes,
) -> Result<(ModelId, Bytes), ApiError> {
    let Some(canonical) = ctx.config.model.canonical_alias(&model.0) else {
        return Ok((model, body));
    };
    // Keep every other JSON value verbatim, including numbers outside f64's
    // range, for the engine to validate rather than rounding or rejecting them.
    let mut fields: BTreeMap<String, &serde_json::value::RawValue> = serde_json::from_slice(&body)
        .map_err(|_| ApiError::BadRequest("invalid request: body must be a JSON object".into()))?;
    let encoded = serde_json::value::to_raw_value(&canonical)
        .map_err(|error| ApiError::Internal(error.into()))?;
    fields.insert("model".into(), &encoded);
    let body = serde_json::to_vec(&fields)
        .map_err(|error| ApiError::Internal(error.into()))?
        .into();
    Ok((ModelId(canonical), body))
}

/// Prefill and decode engines serve generation only.
fn require_plain_workers(ctx: &AppContext, model: &ModelId, path: &str) -> Result<(), ApiError> {
    let registered = ctx.registry.workers_for(model);
    if registered.iter().any(|w| w.mode() != WorkerMode::Plain) {
        return Err(ApiError::BadRequest(format!(
            "{path} is not served by prefill-decode workers"
        )));
    }
    Ok(())
}

/// A model's routing state, resolved before the request is prepared.
enum ModelRouting<'a> {
    Legacy(Arc<dyn Policy>),
    Reorg(&'a BucketResolver),
}

impl<'a> ModelRouting<'a> {
    fn lookup(ctx: &'a AppContext, model: &ModelId) -> Result<Self, ApiError> {
        let routing = match &ctx.chat_routing {
            ChatRouting::Legacy => ctx.policies.get(model).map(Self::Legacy),
            ChatRouting::Reorg(resolvers) => resolvers.get(model).map(Self::Reorg),
        };
        routing.ok_or_else(|| ApiError::ModelNotFound(model.0.clone()))
    }

    fn needs_request_tokens(&self, ctx: &AppContext) -> bool {
        match self {
            Self::Legacy(policy) => policy.needs_request_tokens() || ctx.config.model.dp_aware,
            // The same predicate gates `--no-tokenizer` at startup,
            // so a load-only bucket skips the body parse.
            Self::Reorg(resolver) => resolver.needs_request_tokens(),
        }
    }

    /// Select workers for `request` and forward it to them. An attempt that
    /// fails before any response reaches the client is retried, after a
    /// backoff, on workers it has not tried, up to `--retry-max-attempts`.
    async fn dispatch(
        &self,
        ctx: &AppContext,
        mut request: PreparedRequest,
        headers: HeaderMap,
        start: Instant,
        mut selected: Option<SelectedWorkers>,
    ) -> Result<Response<Body>, ApiError> {
        let mut excluded = Vec::new();
        let mut failed = None;
        let mut duration = None;
        for attempt in 0..ctx.config.proxy.max_attempts.get() {
            if ctx.weighted_queue.is_some() && start.elapsed() >= ctx.request_budget() {
                return failed.ok_or_else(|| ApiError::StaleRequestExpired {
                    model: request.model.0.clone(),
                });
            }
            if attempt > 0 {
                // A retry never starts past the request's deadline, so the
                // backoff is capped by what remains of it. Backing off before
                // selecting lets the pick see fresh breaker and load state.
                let deadline = ctx.request_budget();
                let Some(remaining) = deadline.checked_sub(start.elapsed()) else {
                    break;
                };
                tokio::time::sleep(ctx.config.proxy.backoff(attempt).min(remaining)).await;
                if start.elapsed() >= deadline {
                    break;
                }
            }
            let picked = if let Some(workers) = selected.take() {
                Ok(workers)
            } else if ctx.backend_capacity.is_some() {
                backend_queue::select_for_retry(ctx, start, &request.model, |blocked| {
                    let mut excluded = excluded.clone();
                    excluded.extend(blocked);
                    let request = &request;
                    let headers = &headers;
                    async move { self.select_workers(ctx, request, headers, &excluded).await }
                })
                .await
            } else {
                self.select_workers(ctx, &request, &headers, &excluded)
                    .await
            };
            let workers = match picked {
                Ok(workers) => workers,
                // Every eligible worker already failed this request: report the last failure.
                Err(error) => return failed.ok_or(error),
            };
            if failed.is_some() {
                ctx.metrics.record_retry(&request.model.0);
            }
            let duration = duration
                .get_or_insert_with(|| RequestDurationGuard::new(ctx, &request.model, start));
            let attempt =
                forward_request(ctx, &mut request, workers, headers.clone(), start, duration)
                    .await?;
            if attempt.retry_excluding.is_empty() {
                return Ok(attempt.response);
            }
            excluded.extend(attempt.retry_excluding);
            failed = Some(attempt.response);
        }
        Ok(failed.expect("at least one attempt"))
    }

    /// Pick a plain worker, or a prefill worker followed by a decode peer in PD mode,
    /// never one in `excluded`.
    async fn select_workers(
        &self,
        ctx: &AppContext,
        request: &PreparedRequest,
        headers: &HeaderMap,
        excluded: &[WorkerId],
    ) -> Result<SelectedWorkers, ApiError> {
        match self {
            Self::Legacy(policy) => {
                // Find healthy workers: the prefill pool in PD mode, otherwise the plain pool.
                let resolver = PdPoolResolver::new(Arc::clone(&ctx.registry)).excluding(excluded);
                let candidates = resolver
                    .prefill_candidates(&request.model)
                    .map_err(|error| pool_error(error, &request.model))?;
                select_workers(
                    ctx,
                    request,
                    headers,
                    policy.as_ref(),
                    &candidates,
                    &resolver,
                )
                .await
            }
            Self::Reorg(resolver) => {
                reorg::select_workers(ctx, resolver, request, headers, excluded).await
            }
        }
    }
}

pub(crate) fn pool_error(error: PdResolveError, model: &ModelId) -> ApiError {
    let model = model.0.clone();
    match error {
        PdResolveError::NoHealthyWorkers => ApiError::NoHealthyWorkers { model },
        PdResolveError::NoPrefillWorkersAvailable => ApiError::NoPrefillWorkersAvailable { model },
        PdResolveError::NoDecodeWorkersAvailable => ApiError::NoDecodeWorkersAvailable { model },
    }
}

async fn select_workers(
    ctx: &AppContext,
    request: &PreparedRequest,
    headers: &HeaderMap,
    policy: &dyn Policy,
    candidates: &[Arc<Worker>],
    resolver: &PdPoolResolver,
) -> Result<SelectedWorkers, ApiError> {
    // Find cached prompt prefixes and capture engine load info.
    let routing_context = RoutingContext {
        prefix_matches: lookup_prefix_matches(ctx, request).await?,
        load_snapshot: capture_load_snapshot(ctx, policy, candidates),
        ..RoutingContext::from_headers(ctx, headers)?
    };

    let candidates = prefills_with_decode(ctx, request, candidates, resolver, &routing_context);
    let prefill = pick_prefill_worker(ctx, request, policy, &candidates, &routing_context)?;
    let decode = pick_decode_worker(ctx, request, &prefill, resolver, &routing_context, true)?;
    if ctx.backend_capacity.is_none() {
        record_prefill_route(ctx, routing_context.prefix_matches.as_ref(), &prefill.url);
    }
    Ok(SelectedWorkers {
        prefill,
        decode,
        track_dispatch_timestamps: policy.needs_dispatch_timestamps(),
        reserved_prefill: None,
        reserved_decode: None,
        route_signal: ctx
            .backend_capacity
            .as_ref()
            .and_then(|_| routing_context.prefix_matches.map(Arc::new)),
    })
}

/// Credit the chosen prefill with the prompt's prefix until KV events confirm
/// it. Called only once the whole selection succeeded, so a request that is
/// never dispatched credits nobody.
fn record_prefill_route(ctx: &AppContext, signal: Option<&PrefixLookupResult>, prefill_url: &str) {
    if let (Some(provider), Some(signal)) = (&ctx.radix_tree_prefix_provider, signal) {
        provider.record_route(signal, prefill_url);
    }
}

/// Keep prefills whose version group has a decode that fits this request, so a
/// full group falls back to another. Decode selection has no side effects, while
/// a discarded prefill pick would already have bound affinity.
fn prefills_with_decode(
    ctx: &AppContext,
    request: &PreparedRequest,
    candidates: &[Arc<Worker>],
    resolver: &PdPoolResolver,
    routing: &RoutingContext<'_>,
) -> Vec<Arc<Worker>> {
    let first = candidates.first().map(|p| p.version_group());
    if candidates.iter().all(|p| Some(p.version_group()) == first) {
        return candidates.to_vec();
    }
    // Try strict admission across groups before relaxing capacity in any group.
    for allow_capacity_fallback in [false, true] {
        let mut fits = HashMap::new();
        let kept: Vec<_> = candidates
            .iter()
            .filter(|p| {
                *fits.entry(p.version_group()).or_insert_with(|| {
                    pick_decode_worker(ctx, request, p, resolver, routing, allow_capacity_fallback)
                        .is_ok()
                })
            })
            .cloned()
            .collect();
        if !kept.is_empty() {
            return kept;
        }
    }
    // With no group fitting, keep them all so the pick reports the real error.
    candidates.to_vec()
}

fn capture_load_snapshot(
    ctx: &AppContext,
    policy: &dyn Policy,
    candidates: &[Arc<Worker>],
) -> Option<EngineReportedLoadSnapshot> {
    let needed = policy.needs_load_snapshot()
        || candidates
            .iter()
            .any(|worker| worker.mode() == WorkerMode::Prefill);
    needed.then(|| ctx.engine_reported_load.capture_snapshot(Instant::now()))
}

struct RoutingContext<'a> {
    prefix_matches: Option<PrefixLookupResult>,
    load_snapshot: Option<EngineReportedLoadSnapshot>,
    ttft_slo_ms: Option<u64>,
    tps_slo: Option<f64>,
    routing_key: Option<&'a str>,
    session_id: Option<&'a str>,
}

impl<'a> RoutingContext<'a> {
    /// Header-derived selection inputs; prefix and load fields start empty.
    fn from_headers(ctx: &AppContext, headers: &'a HeaderMap) -> Result<Self, ApiError> {
        // Buckets group workers by token limits and service targets; disabled means one pool per role.
        let (ttft_slo_ms, tps_slo) = if ctx.bucket_selector.is_enabled() {
            (
                parse_optional_positive_u64_header(headers, &X_SGL_TTFT_SLO_MS, "TTFT SLO")?,
                parse_optional_positive_f64_header(headers, &X_SGL_TPS_SLO, "TPS SLO")?,
            )
        } else {
            (None, None)
        };
        let routing_key = ctx
            .config
            .model
            .sticky
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.header_name));
        let session_id = ctx
            .config
            .model
            .affinity
            .as_ref()
            .and_then(|config| nonempty_header(headers, &config.session_id_header));
        Ok(Self {
            prefix_matches: None,
            load_snapshot: None,
            ttft_slo_ms,
            tps_slo,
            routing_key,
            session_id,
        })
    }
}

fn nonempty_header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
}

fn pick_prefill_worker(
    ctx: &AppContext,
    request: &PreparedRequest,
    policy: &dyn Policy,
    candidates: &[Arc<Worker>],
    routing: &RoutingContext<'_>,
) -> Result<Arc<Worker>, ApiError> {
    let affinity = ctx.config.model.affinity.as_ref();
    select_prefill_worker(&PrefillSelectionInputs {
        policy,
        policy_kind: ctx.config.model.policy,
        bucket_selector: ctx.bucket_selector.as_ref(),
        metrics: ctx.metrics.as_ref(),
        model_id: &request.model,
        body: Some(&request.body),
        routing_key: routing.routing_key,
        session_id: routing.session_id,
        request_input_tokens: request.input_token_count as u64,
        request_sequence_tokens: request.sequence_token_count as u64,
        request_tokens: request.tokens.as_ref().map(|tokens| tokens.ids.as_slice()),
        cache_namespace: &request.cache_namespace,
        external_prefix: routing.prefix_matches.as_ref(),
        load_snapshot: routing.load_snapshot.as_ref(),
        workers: candidates,
        ttft_slo_ms: routing.ttft_slo_ms,
        tps_slo: routing.tps_slo,
        session_affinity_mode: affinity
            .map(|config| config.session_affinity_mode)
            .unwrap_or(SessionAffinityMode::Bucket),
        worker_queue_limit: affinity.and_then(|config| config.worker_queue_limit),
        saturation_queue_floor: affinity.and_then(|config| config.saturation_queue_floor),
        min_load_choices: affinity
            .map(|config| config.min_load_choices)
            .unwrap_or(DEFAULT_MIN_LOAD_CHOICES),
        route_by_uncached_tokens: affinity.is_some_and(|config| config.route_by_uncached_tokens),
    })
    .map_err(|reason| policy_selection_failed(ctx, &request.model.0, reason))
}

fn pick_decode_worker(
    ctx: &AppContext,
    request: &PreparedRequest,
    prefill: &Worker,
    resolver: &PdPoolResolver,
    routing: &RoutingContext<'_>,
    allow_capacity_fallback: bool,
) -> Result<Option<Arc<Worker>>, ApiError> {
    if prefill.mode() != WorkerMode::Prefill {
        return Ok(None);
    }
    // Only a decode worker in the prefill's version group can receive its KV.
    let candidates = resolver
        .decode_peers(&request.model, prefill)
        .map_err(|error| pool_error(error, &request.model))?;
    let decode = select_decode_peer(&DecodeSelectionInputs {
        decode_policy_kind: ctx.config.model.decode_policy,
        allow_capacity_fallback,
        bucket_selector: ctx.bucket_selector.as_ref(),
        model_id: &request.model,
        prefill_url: &prefill.url,
        decode_workers: &candidates,
        request_input_tokens: request.input_token_count as u64,
        request_sequence_tokens: request.sequence_token_count as u64,
        requested_max_output_tokens: request.output_tokens,
        expected_peak_sequence_tokens: request.expected_peak_sequence_tokens,
        ttft_slo_ms: routing.ttft_slo_ms,
        tps_slo: routing.tps_slo,
        load_snapshot: routing.load_snapshot.as_ref(),
    })
    .ok_or_else(|| ApiError::NoDecodeWorkersAvailable {
        model: request.model.0.clone(),
    })?;
    Ok(Some(decode))
}

/// Ask which workers already hold a KV prefix for this prompt; not a worker pick.
async fn lookup_prefix_matches(
    ctx: &AppContext,
    request: &PreparedRequest,
) -> Result<Option<PrefixLookupResult>, ApiError> {
    let namespace = &request.cache_namespace;
    let tokens = request.tokens.as_ref();
    let remote = ctx
        .prefix_index
        .as_ref()
        .zip(tokens)
        .and_then(|(index, tokens)| {
            let hashes = ctx.block_size_oracle.block_hashes(&tokens.ids, namespace)?;
            Some((index, hashes))
        });
    let signal = match remote {
        // Remote indexer: match the prompt's block hashes against the KV index.
        Some((index, hashes)) => {
            let query_blocks = hashes.len();
            let outcome = if hashes.is_empty() {
                sgl_kv_indexer::PrefixOutcome::Empty
            } else {
                resolve_prefix_query(index.match_prefix(hashes).await, &request.model.0)?
            };
            Some(PrefixLookupResult {
                outcome,
                query_blocks,
                pending_winners: Vec::new(),
                block_hashes: None,
                media_hashes: None,
                media_winners: Vec::new(),
            })
        }
        // Without usable indexer inputs, try the in-process radix tree.
        None => ctx
            .radix_tree_prefix_provider
            .as_ref()
            .zip(tokens)
            .and_then(|(provider, tokens)| provider.match_request_tokens(&tokens.ids, namespace)),
    };
    Ok(signal)
}

fn policy_selection_failed(
    ctx: &AppContext,
    model: &str,
    reason: PolicySelectionFailureReason,
) -> ApiError {
    ctx.metrics
        .record_policy_selection_failure(ctx.config.model.policy, reason);
    tracing::warn!(
        policy = %ctx.config.model.policy,
        reason = reason.as_str(),
        model,
        "prefill policy selection failed"
    );
    ApiError::PolicySelectionFailed {
        model: model.to_owned(),
    }
}

fn resolve_prefix_query(
    result: Result<sgl_kv_indexer::PrefixOutcome, sgl_kv_indexer::PrefixIndexError>,
    model: &str,
) -> Result<sgl_kv_indexer::PrefixOutcome, ApiError> {
    use sgl_kv_indexer::PrefixIndexError;
    match result {
        Ok(outcome) => Ok(outcome),
        Err(
            error @ (PrefixIndexError::Overloaded
            | PrefixIndexError::Timeout
            | PrefixIndexError::Unreachable),
        ) => {
            tracing::warn!(%model, error = %error, "KV Indexer unavailable; falling back to min-load routing");
            Ok(sgl_kv_indexer::PrefixOutcome::Empty)
        }
        Err(error @ PrefixIndexError::QueryTooLarge) => {
            tracing::warn!(%model, error = %error, "prompt exceeds the KV Indexer query size limit; falling back to min-load routing");
            Ok(sgl_kv_indexer::PrefixOutcome::Empty)
        }
        Err(error) => {
            tracing::warn!(%model, error = %error, "KV Indexer rejected the query");
            Err(ApiError::PolicySelectionFailed {
                model: model.to_string(),
            })
        }
    }
}

fn parse_optional_positive_u64_header(
    headers: &HeaderMap,
    name: &HeaderName,
    label: &str,
) -> Result<Option<u64>, ApiError> {
    let Some(value) = headers.get(name) else {
        return Ok(None);
    };
    let raw = value
        .to_str()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be ASCII")))?;
    let parsed = raw
        .parse::<u64>()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be a positive integer")))?;
    if parsed == 0 {
        return Err(ApiError::BadRequest(format!(
            "{label} header must be a positive integer"
        )));
    }
    Ok(Some(parsed))
}

fn parse_optional_positive_f64_header(
    headers: &HeaderMap,
    name: &HeaderName,
    label: &str,
) -> Result<Option<f64>, ApiError> {
    let Some(value) = headers.get(name) else {
        return Ok(None);
    };
    let raw = value
        .to_str()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be ASCII")))?;
    let parsed = raw
        .parse::<f64>()
        .map_err(|_| ApiError::BadRequest(format!("{label} header must be a positive number")))?;
    if !parsed.is_finite() || parsed <= 0.0 {
        return Err(ApiError::BadRequest(format!(
            "{label} header must be a finite positive number"
        )));
    }
    Ok(Some(parsed))
}

/// The OpenAI settings every worker of `model` reports; `None` if any is unread or they differ.
fn model_openai_settings(ctx: &AppContext, model: &ModelId) -> Option<Arc<OpenAiSettings>> {
    let workers = ctx.registry.workers_for(model);
    let first = Arc::clone(workers.first()?.openai_settings()?);
    let agree = workers.iter().all(|w| w.openai_settings() == Some(&first));
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !agree && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(model = %model.0, "workers report different OpenAI server args; \
            serving OpenAI requests through the engines' own routes");
    }
    agree.then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::off_worker::test_support::{slow_chat_body, slow_template_dir, time_beside_a_timer};
    use crate::tokenizer::TokenizerRegistry;
    use std::time::Duration;

    #[test]
    fn max_body_bytes_resolves_from_the_env_value() {
        use std::ffi::OsStr;
        let resolve = |v: Option<&str>| resolve_max_body_bytes(v.map(OsStr::new));
        // Unset or empty: the default, no warning.
        for unset in [None, Some(""), Some("  ")] {
            assert_eq!(
                resolve(unset),
                (MAX_CHAT_BODY_BYTES, BodyCapSource::Default),
                "{unset:?}"
            );
        }
        // A positive byte count, larger or smaller than the default.
        assert_eq!(resolve(Some("268435456")), (256 << 20, BodyCapSource::Env));
        assert_eq!(resolve(Some(" 1024\n")), (1024, BodyCapSource::Env));
        // Zero and unparsable values keep the default and say why.
        for bad in [
            "0",
            "-1",
            "256MiB",
            "1.5",
            "0x100",
            "99999999999999999999999",
        ] {
            let (bytes, source) = resolve(Some(bad));
            assert_eq!(bytes, MAX_CHAT_BODY_BYTES, "{bad:?}");
            assert!(
                matches!(source, BodyCapSource::Invalid(_)),
                "{bad:?}: {source:?}"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let (bytes, source) = resolve_max_body_bytes(Some(OsStr::from_bytes(b"\xff")));
            assert_eq!(bytes, MAX_CHAT_BODY_BYTES);
            assert!(matches!(source, BodyCapSource::Invalid(_)));
        }
    }

    #[test]
    fn aliases_match_whole_names_and_the_longest_lora_prefix() {
        let mut ctx = AppContext::stub();
        ctx.config.model.id = "s3://bucket/served".into();
        ctx.config.model.aliases = vec![
            "s3".into(),
            "short".into(),
            "s3://bucket/model".into(),
            "s3://bucket/model:version".into(),
        ];
        for (input, expected) in [
            ("s3://bucket/served", None),
            ("s3://bucket/served:adapter", None),
            ("short", Some("s3://bucket/served")),
            ("short:adapter", Some("s3://bucket/served:adapter")),
            ("s3://bucket/model", Some("s3://bucket/served")),
            ("s3://bucket/model:version", Some("s3://bucket/served")),
            (
                "s3://bucket/model:version:adapter",
                Some("s3://bucket/served:adapter"),
            ),
            ("unknown:adapter", None),
        ] {
            assert_eq!(
                ctx.config.model.canonical_alias(input).as_deref(),
                expected,
                "{input}"
            );
        }
    }

    #[test]
    fn alias_rewrite_preserves_other_json_values() {
        let mut ctx = AppContext::stub();
        ctx.config.model.aliases = vec!["s3://bucket/model".into()];
        let body = Bytes::from_static(
            br#"{"model":"s3://bucket/model","temperature":1e400,"extra":{"n":18446744073709551617,"text":"s3://bucket/model"}}"#,
        );
        let (model, body) =
            canonicalize_model_alias(&ctx, ModelId("s3://bucket/model".into()), body).unwrap();
        assert_eq!(model.0, "stub-model");
        let fields: BTreeMap<String, &serde_json::value::RawValue> =
            serde_json::from_slice(&body).unwrap();
        assert_eq!(fields["model"].get(), r#""stub-model""#);
        assert_eq!(fields["temperature"].get(), "1e400");
        assert_eq!(
            fields["extra"].get(),
            r#"{"n":18446744073709551617,"text":"s3://bucket/model"}"#
        );
        let original = Bytes::from_static(br#"{ "model": "stub-model", "temperature": 1e400 }"#);
        let (_, unchanged) =
            canonicalize_model_alias(&ctx, ModelId("stub-model".into()), original.clone()).unwrap();
        assert_eq!(unchanged, original);
    }

    #[test]
    fn unavailable_indexer_degrades_to_empty_prefix_signal() {
        for error in [
            sgl_kv_indexer::PrefixIndexError::Overloaded,
            sgl_kv_indexer::PrefixIndexError::Timeout,
            sgl_kv_indexer::PrefixIndexError::Unreachable,
            sgl_kv_indexer::PrefixIndexError::QueryTooLarge,
        ] {
            assert_eq!(
                resolve_prefix_query(Err(error.clone()), "tiny").unwrap(),
                sgl_kv_indexer::PrefixOutcome::Empty,
                "{error} should degrade"
            );
        }
    }

    #[test]
    fn rejected_indexer_query_still_fails_selection() {
        assert!(matches!(
            resolve_prefix_query(
                Err(sgl_kv_indexer::PrefixIndexError::Rejected(
                    sgl_kv_indexer::RpcCode::InvalidArgument
                )),
                "tiny"
            ),
            Err(ApiError::PolicySelectionFailed { .. })
        ));
    }

    /// A routable context over [`slow_template_dir`] that tokenizes chat
    /// requests in `prepare`. The directory must outlive the registry load.
    fn slow_render_ctx(dir: &std::path::Path) -> AppContext {
        let mut ctx = AppContext::stub();
        ctx.config.model.tokenizer_path = Some(dir.join("tokenizer.json").to_str().unwrap().into());
        // A token-aware route, so `prepare` renders and tokenizes the chat.
        ctx.config.model.dp_aware = true;
        ctx.preprocessor = Preprocessor::new(
            &ctx.config.model,
            Arc::new(TokenizerRegistry::load_from_config(&ctx.config).unwrap()),
            Arc::clone(&ctx.metrics),
        );
        ctx.policies.insert(
            ModelId("stub-model".into()),
            Arc::new(crate::policies::round_robin::RoundRobinPolicy::new()),
        );
        ctx
    }

    /// With ONE worker, a slow chat render in `prepare` must not keep another
    /// task's timer from firing.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_slow_chat_render_leaves_the_runtime_serving() {
        let dir = slow_template_dir();
        let ctx = Arc::new(slow_render_ctx(dir.path()));
        let body = slow_chat_body(
            |b| {
                assert!(ctx
                    .preprocessor
                    .tokenizers()
                    .encode_chat("stub-model", b)
                    .is_some())
            },
            Duration::from_millis(400),
        );
        let body = Bytes::from(body.to_string());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let (took, ticked_after) = time_beside_a_timer(move || async move {
            let tokens = prepare(&ctx, Endpoint::Chat, &HeaderMap::new(), body)
                .await
                .map(|(request, _)| request.tokens.is_some())
                .map_err(|e| format!("{e:?}"));
            tx.send(tokens).unwrap();
        })
        .await;
        assert_eq!(
            rx.await.unwrap(),
            Ok(true),
            "prepare must have rendered and tokenized the chat"
        );
        assert!(
            ticked_after < took / 2,
            "timer task waited {ticked_after:?} while prepare took {took:?}"
        );
    }
}
