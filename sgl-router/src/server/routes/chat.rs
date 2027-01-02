// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

mod forward;
mod openai;
mod pd_metadata;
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
use crate::server::metrics::{MediaCounts, PolicySelectionFailureReason, RequestLogContext};
use crate::server::spans::attr;
use crate::server::spans::{self, stage_span};
use crate::state::load_monitor::engine_reported_load::EngineReportedLoadSnapshot;
use crate::workers::{ModalitySupport, Worker};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, Response};
use bytes::Bytes;
use forward::{
    forward_request, forward_request_grpc, prefill_answers_alone, RequestDurationGuard,
    SelectedWorkers,
};
use preparation::{
    parse_embedding_request, parse_routing_fields, PreparedRequest, CHAT_PATH, CLASSIFY_PATH,
    COMPLETIONS_PATH, EMBEDDINGS_PATH, GENERATE_PATH, RERANK_PATH,
};
use sglang_api_types::api::v1::{token_ids_or_list, GenerateRequest, TokenIds, TokenIdsOrList};
use sglang_processor::openai::OpenAiSettings;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;
use tracing::Instrument;
use tracing_opentelemetry::OpenTelemetrySpanExt;

pub(super) const MESSAGES_STREAM_HEADER: &str = "x-sgl-messages-stream";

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
    mut headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    headers.remove(MESSAGES_STREAM_HEADER);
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

pub(super) async fn serve_http(
    ctx: Arc<AppContext>,
    endpoint: Endpoint,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response<Body>, ApiError> {
    let start = Instant::now();
    let (mut request, routing) = prepare(&ctx, endpoint, &headers, body).await?;
    reject_unsupported_media(&ctx, &request.model, &request.media)?;
    request.prefetch_media(&ctx).await?;
    routing.dispatch(&ctx, request, headers, start).await
}

/// Reject media the served model cannot read, instead of letting the request
/// fail deep inside the engine's multimodal processor. A modality is
/// unsupported only when every media-reading worker of the model reports its
/// `has_*_understanding` as `false` on `/model_info` (sglang#62720); a worker
/// with no verdict (an older engine, or an unanswered introspection) keeps
/// the router forwarding. Only video gates today; see `unsupported_modality`.
fn reject_unsupported_media(
    ctx: &AppContext,
    model: &ModelId,
    media: &MediaCounts,
) -> Result<(), ApiError> {
    if *media == MediaCounts::default() {
        return Ok(());
    }
    let workers = ctx.registry.workers_for(model);
    if let Some(modality) = unsupported_modality(&workers, media) {
        return Err(ApiError::BadRequest(format!(
            "the served model does not support {modality} input"
        )));
    }
    Ok(())
}

/// The first modality of `media` that every media-reading worker in `workers`
/// reports it cannot read; `None` when no such worker exists. Decode workers
/// do not vote: they never run multimodal preprocessing and commonly serve
/// with `--language-model-only`, whose all-`false` verdicts describe that
/// process, not the model — and a transiently prefill-less fleet must answer
/// "no prefill available", not 400.
///
/// Only the video verdict gates: `has_video_understanding` is derived from
/// the model's multimodal processor (sglang#62720) and absent on engines
/// that predate the audit. `has_image_understanding` / `has_audio_understanding`
/// are config-shape heuristics with live false negatives — Qwen3-Omni reports
/// image `false` while serving images, because only
/// `thinker_config.vision_config` exists — so gating on them would 400 valid
/// traffic; they ride on `ModalitySupport` for the engine-side audit to unlock.
fn unsupported_modality(workers: &[Arc<Worker>], media: &MediaCounts) -> Option<&'static str> {
    let cannot_read = |pick: fn(&ModalitySupport) -> Option<bool>| {
        let mut readers = workers
            .iter()
            .filter(|w| w.mode() != WorkerMode::Decode)
            .peekable();
        readers.peek().is_some() && readers.all(|w| pick(&w.modality_support()) == Some(false))
    };
    if media.videos > 0 && cannot_read(|m| m.video) {
        return Some("video");
    }
    None
}

/// Route one native Generate request without converting it through JSON.
pub async fn route_generate(
    ctx: &AppContext,
    mut request: GenerateRequest,
    headers: HeaderMap,
) -> (Result<GrpcResponse, ApiError>, Option<RequestLogContext>) {
    let start = Instant::now();
    let span = stage_span!("router.prepare", "internal", 2);
    // Nothing in the preparation awaits, so the span is entered, not instrumented.
    // It is left before the dispatch, which belongs to the request span.
    let prepared = {
        let _entered = span.enter();
        (|| {
            let model = ModelId(ctx.config.model.id.clone());
            let routing = ModelRouting::lookup(ctx, &model)?;
            let view = RoutingView::try_from(&request)?;
            reject_unsupported_media(ctx, &model, &view.media)?;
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
        })()
    };
    if !span.is_none() {
        span.set_attribute(attr::ENDPOINT, "/sglang.api.v1.SglangService/Generate");
        match &prepared {
            Ok((request, _)) => {
                span.set_attribute(attr::REQUEST_INPUT_TOKENS, request.input_token_count as i64)
            }
            Err(error) => spans::set_response_status(&span, error.status_code().as_u16()),
        }
    }
    // The span closes here: what follows belongs to the request's span.
    drop(span);
    match prepared {
        Ok((mut prepared, routing)) => {
            forward_request_grpc(request, ctx, &mut prepared, &routing, headers, start).await
        }
        Err(error) => (Err(error), None),
    }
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
    let span = stage_span!("router.prepare", "internal", 2);
    // Nothing in the preparation awaits, so the span is entered, not instrumented.
    let _entered = span.enter();
    let prepared =
        off_worker::run_for_body(body.len(), || prepare_now(ctx, endpoint, headers, body));
    if !span.is_none() {
        span.set_attribute(attr::ENDPOINT, endpoint.path());
        match &prepared {
            Ok((request, _)) => {
                span.set_attribute(attr::REQUEST_INPUT_TOKENS, request.input_token_count as i64)
            }
            Err(error) => spans::set_response_status(&span, error.status_code().as_u16()),
        }
    }
    prepared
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
            let workers = ctx.registry.workers_for(&model);
            ctx.preprocessor.openai(
                model_openai_settings(&workers, &model)
                    .as_ref()
                    .map(|s| s.as_deref())
                    .map_err(|_| ()),
                path,
                model,
                fields,
                headers,
                body,
                needs_tokens,
                ctx.config.server.strict_openai_lowering,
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

/// Whether a selection could still land on workers the request has not tried:
/// a plain worker, or in PD mode a prefill and a decode. A retry with nowhere
/// to go returns the last failure at once, without a backoff.
fn has_untried_worker(ctx: &AppContext, model: &ModelId, excluded: &[WorkerId]) -> bool {
    let workers = ctx.registry.workers_for(model);
    let untried = |mode| {
        workers
            .iter()
            .any(|w| w.mode() == mode && !excluded.contains(&w.id))
    };
    untried(WorkerMode::Plain) || (untried(WorkerMode::Prefill) && untried(WorkerMode::Decode))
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
        // `--dp-aware` places the prompt on the rank holding its prefix under either path.
        let dp_aware = ctx.config.model.dp_aware;
        match self {
            Self::Legacy(policy) => policy.needs_request_tokens() || dp_aware,
            // The resolver's predicate also gates `--no-tokenizer` at startup,
            // so a load-only bucket without `--dp-aware` skips the body parse.
            Self::Reorg(resolver) => resolver.needs_request_tokens() || dp_aware,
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
    ) -> Result<Response<Body>, ApiError> {
        let mut excluded = Vec::new();
        let mut failed = None;
        let mut duration = None;
        for attempt in 0..ctx.config.proxy.max_attempts.get() {
            if attempt > 0 {
                if !has_untried_worker(ctx, &request.model, &excluded) {
                    break;
                }
                // A retry never starts past the request's stale deadline, so the
                // backoff is capped by what remains of it. Backing off before
                // selecting lets the pick see fresh breaker and load state.
                let deadline = ctx.router_inflight_load.stale_request_timeout();
                let Some(remaining) = deadline.checked_sub(start.elapsed()) else {
                    break;
                };
                tokio::time::sleep(ctx.config.proxy.backoff(attempt).min(remaining)).await;
                if start.elapsed() >= deadline {
                    break;
                }
            }
            let workers = match self
                .select_workers(ctx, &request, &headers, &excluded, attempt)
                .await
            {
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
        attempt: u32,
    ) -> Result<SelectedWorkers, ApiError> {
        let span = stage_span!("router.select", "internal", 2);
        if !span.is_none() {
            span.set_attribute(attr::SELECT_ATTEMPT, i64::from(attempt));
            span.set_attribute(attr::POLICY, policy_name(ctx));
        }
        let selected = self
            .pick_workers(ctx, request, headers, excluded)
            .instrument(span.clone())
            .await;
        match &selected {
            Ok(workers) if !span.is_none() => {
                // A request the prefill answers alone never reaches decode.
                let decode = workers
                    .decode
                    .as_ref()
                    .filter(|_| !prefill_answers_alone(ctx, request, &workers.prefill));
                let worker = decode.unwrap_or(&workers.prefill);
                span.set_attribute(attr::WORKER_URL, worker.url.clone());
                if decode.is_some() {
                    span.set_attribute(attr::PREFILL_WORKER_URL, workers.prefill.url.clone());
                }
            }
            Ok(_) => {}
            Err(error) => spans::set_response_status(&span, error.status_code().as_u16()),
        }
        selected
    }

    async fn pick_workers(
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

/// The `--policy` name as it is written on the command line.
fn policy_name(ctx: &AppContext) -> String {
    use clap::ValueEnum as _;
    let policy = ctx.config.model.policy.to_possible_value();
    policy.map_or_else(|| "unknown".into(), |value| value.get_name().to_owned())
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
    let prefix_matches = lookup_prefix_matches(ctx, request).await?;
    let routing_context = RoutingContext {
        prefix_matches,
        load_snapshot: capture_load_snapshot(ctx, policy, candidates),
        ..RoutingContext::from_headers(ctx, headers)?
    };

    let candidates = prefills_with_decode(ctx, request, candidates, resolver, &routing_context);
    let prefill = pick_prefill_worker(ctx, request, policy, &candidates, &routing_context)?;
    let decode = pick_decode_worker(ctx, request, &prefill, resolver, &routing_context, true)?;
    record_prefill_route(ctx, routing_context.prefix_matches.as_ref(), &prefill.url);
    Ok(SelectedWorkers {
        cold_prefill_dp_rank: None,
        cold_reservation: None,
        prefill,
        decode,
        track_dispatch_timestamps: policy.needs_dispatch_timestamps(),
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
            let span = spans::prefix_lookup_span("client", index.endpoint());
            let query_blocks = hashes.len();
            let matched = if hashes.is_empty() {
                Ok(sgl_kv_indexer::PrefixOutcome::Empty)
            } else {
                index.match_prefix(hashes).instrument(span.clone()).await
            };
            spans::set_prefix_lookup(&span, "client", query_blocks, matched.as_ref());
            let outcome = resolve_prefix_query(matched, &request.model.0)?;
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
        None => {
            // Without a tree or tokens there is no lookup, so no span.
            match ctx.radix_tree_prefix_provider.as_ref().zip(tokens) {
                Some((provider, tokens)) => {
                    let span = spans::prefix_lookup_span("internal", None);
                    let lookup = provider.match_request_tokens(&tokens.ids, namespace);
                    if let Some(lookup) = &lookup {
                        spans::set_prefix_lookup(
                            &span,
                            "internal",
                            lookup.query_blocks,
                            Ok(&lookup.outcome),
                        );
                    }
                    lookup
                }
                None => None,
            }
        }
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

/// OpenAI settings shared by every worker of `model`: `Ok(Some(settings))` when all
/// agree, `Ok(None)` when none report them, and `Err(())` when workers disagree.
fn model_openai_settings(
    workers: &[Arc<Worker>],
    model: &ModelId,
) -> Result<Option<Arc<OpenAiSettings>>, ()> {
    let first = workers.first().and_then(|w| w.openai_settings());
    if workers.iter().all(|w| w.openai_settings() == first) {
        return Ok(first.cloned());
    }
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(model = %model.0, "workers report different OpenAI server args; serving OpenAI requests through the engines' own routes");
    }
    Err(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::off_worker::test_support::{slow_chat_body, slow_template_dir, time_beside_a_timer};
    use crate::tokenizer::TokenizerRegistry;
    use std::time::Duration;

    fn media_worker(image: Option<bool>, video: Option<bool>) -> Arc<Worker> {
        pd_media_worker(WorkerMode::Plain, image, video)
    }

    fn pd_media_worker(mode: WorkerMode, image: Option<bool>, video: Option<bool>) -> Arc<Worker> {
        let spec = crate::discovery::WorkerSpec {
            id: WorkerId("http://w".into()),
            url: "http://w".into(),
            mode,
            model_ids: vec![ModelId("m".into())],
            bootstrap_port: None,
            version_group: None,
            services: Default::default(),
        };
        let profile = crate::workers::EngineProfile {
            modality_support: ModalitySupport {
                image,
                audio: None,
                video,
            },
            ..crate::workers::WireProtocol::Http1.into()
        };
        Arc::new(Worker::with_cb_config(spec, None, profile))
    }

    #[test]
    fn media_gate_rejects_only_on_unanimous_false() {
        let video_request = MediaCounts {
            images: 1,
            videos: 2,
            audios: 0,
        };
        let image = Some(true);
        // No workers, no verdict, or a disagreeing fleet: keep forwarding.
        assert_eq!(unsupported_modality(&[], &video_request), None);
        assert_eq!(
            unsupported_modality(&[media_worker(image, None)], &video_request),
            None
        );
        assert_eq!(
            unsupported_modality(
                &[
                    media_worker(image, Some(false)),
                    media_worker(image, Some(true))
                ],
                &video_request
            ),
            None
        );
        assert_eq!(
            unsupported_modality(
                &[media_worker(image, Some(false)), media_worker(image, None)],
                &video_request
            ),
            None
        );
        // Every worker reports no video: the video request is named, an
        // image-only or text-only one still passes.
        let no_video = [
            media_worker(image, Some(false)),
            media_worker(image, Some(false)),
        ];
        assert_eq!(
            unsupported_modality(&no_video, &video_request),
            Some("video")
        );
        assert_eq!(
            unsupported_modality(
                &no_video,
                &MediaCounts {
                    images: 1,
                    ..Default::default()
                }
            ),
            None
        );
        assert_eq!(
            unsupported_modality(&no_video, &MediaCounts::default()),
            None
        );
        // Only the audited video verdict gates: a unanimous image `false`
        // (Qwen3-Omni misreports it while serving images) never rejects, and
        // a text-only model still gates the video it carries.
        let text_only = [media_worker(Some(false), Some(false))];
        assert_eq!(
            unsupported_modality(&text_only, &video_request),
            Some("video")
        );
        assert_eq!(
            unsupported_modality(
                &text_only,
                &MediaCounts {
                    images: 1,
                    ..Default::default()
                }
            ),
            None
        );
    }

    /// Decode workers never read media (`--language-model-only` reports every
    /// modality `false` for the process, not the model), so only prefills vote.
    #[test]
    fn media_gate_ignores_decode_worker_verdicts() {
        let video_request = MediaCounts {
            images: 0,
            videos: 1,
            audios: 0,
        };
        // Healthy VLM PD pair: the prefill's verdict decides, whatever the
        // decode reports — unanimous prefill `false` still gates...
        let lm_only_decode = || pd_media_worker(WorkerMode::Decode, Some(false), Some(false));
        let pd_image_only = [
            pd_media_worker(WorkerMode::Prefill, Some(true), Some(false)),
            lm_only_decode(),
        ];
        assert_eq!(
            unsupported_modality(&pd_image_only, &video_request),
            Some("video")
        );
        // ...a decode `false` never vetoes a capable prefill...
        let pd_video_capable = [
            pd_media_worker(WorkerMode::Prefill, Some(true), Some(true)),
            lm_only_decode(),
        ];
        assert_eq!(
            unsupported_modality(&pd_video_capable, &video_request),
            None
        );
        // ...and a transiently prefill-less fleet forwards, so the dispatch
        // layer answers "no prefill available" instead of a spurious 400.
        let decode_only = [lm_only_decode()];
        assert_eq!(unsupported_modality(&decode_only, &video_request), None);
    }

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
        ctx.registry
            .add_with_cb(
                crate::discovery::WorkerSpec {
                    id: WorkerId("slow".into()),
                    url: "http://127.0.0.1:1".into(),
                    model_ids: vec![ModelId("stub-model".into())],
                    ..Default::default()
                },
                None,
                crate::workers::EngineProfile {
                    openai: Some(Arc::default()),
                    ..crate::workers::WireProtocol::default().into()
                },
            )
            .unwrap();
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

    /// Served model names containing colons (e.g. `s3://bucket/model`) must
    /// stay in the base-model KV namespace instead of splitting at the first
    /// colon, and only a suffix after `{served}:` selects a LoRA adapter.
    #[tokio::test]
    async fn colon_served_model_name_matches_base_and_adapter_blocks() {
        use crate::config::{AffinityConfig, CacheAwareConfig, CachePrefixProvider, PolicyKind};
        use crate::policies::factory::build_registry;
        use crate::server::app::build_router;
        use crate::state::kv_events::{
            compute_block_hashes, BlockSizeOracle, BlockStored, HashTree, KvWorkerId,
            RadixTreePrefixProvider,
        };
        use crate::tokenizer::prompt::request_tokens_for;
        use axum::http::{Request, StatusCode};
        use axum::routing::post;
        use serde_json::json;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;
        use tokio::net::TcpListener;
        use tower::ServiceExt;

        const COLON_MODEL: &str = "s3://bucket/deepseek-v4-tiny";

        async fn spawn_worker() -> (String, Arc<Mutex<usize>>) {
            let hits = Arc::new(Mutex::new(0usize));
            let route_hits = |hits: Arc<Mutex<usize>>| {
                post(move || {
                    let hits = Arc::clone(&hits);
                    async move {
                        *hits.lock().unwrap() += 1;
                        axum::Json(json!({
                            "id": "ok",
                            "object": "chat.completion",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                            "data": [{"object": "embedding", "embedding": [0.0], "index": 0}],
                        }))
                    }
                })
            };
            let app = axum::Router::new()
                .route("/v1/chat/completions", route_hits(Arc::clone(&hits)))
                .route("/v1/completions", route_hits(Arc::clone(&hits)))
                .route("/v1/embeddings", route_hits(Arc::clone(&hits)));
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            (format!("http://{addr}"), hits)
        }

        let (base_url, base_hits) = spawn_worker().await;
        let (lora_url, lora_hits) = spawn_worker().await;

        let mut ctx = AppContext::stub();
        ctx.config.model.id = COLON_MODEL.into();
        ctx.config.model.aliases = vec!["short".into()];
        ctx.config.model.tokenizer_path =
            Some("tests/fixtures/deepseek_v41_mini/tokenizer.json".into());
        ctx.config.model.policy = PolicyKind::CacheAware;
        ctx.config.model.cache_aware = Some(CacheAwareConfig {
            prefix_provider: CachePrefixProvider::RadixTree,
            ..Default::default()
        });
        ctx.config.model.affinity = Some(AffinityConfig {
            cache_affinity_min_matched_tokens: Some(0),
            cache_candidate_min_workers: 1,
            cache_candidate_ratio: 1.0,
            cache_candidate_max_workers: 1,
            ..Default::default()
        });

        let tokenizers = Arc::new(TokenizerRegistry::load_from_config(&ctx.config).unwrap());
        ctx.preprocessor = Preprocessor::new(
            &ctx.config.model,
            Arc::clone(&tokenizers),
            Arc::clone(&ctx.metrics),
        );

        let model_id = ModelId(COLON_MODEL.into());
        let messages = json!([{"role": "user", "content": "same prompt, two adapters"}]);
        let chat_ids = request_tokens_for(
            &tokenizers,
            &model_id,
            &json!({"model": COLON_MODEL, "messages": messages}),
        )
        .expect("chat prompt tokenizes")
        .ids;
        let comp_prompt = "same completion prompt, two adapters";
        let comp_ids = request_tokens_for(
            &tokenizers,
            &model_id,
            &json!({"model": COLON_MODEL, "prompt": comp_prompt}),
        )
        .expect("completion prompt tokenizes")
        .ids;

        let tree = Arc::new(HashTree::new());
        for (offset, ids) in [(1000i64, &chat_ids), (2000i64, &comp_ids)] {
            tree.insert(
                &KvWorkerId::new(base_url.clone(), 0),
                None,
                &compute_block_hashes(ids, 1),
            );
            tree.store_event(
                &KvWorkerId::new(lora_url.clone(), 0),
                &BlockStored {
                    block_hashes: (0..ids.len()).map(|i| offset + i as i64).collect(),
                    parent_block_hash: None,
                    token_ids: ids.clone(),
                    block_size: 1,
                    lora_id: None,
                    lora_name: Some("adapter-a".into()),
                    cache_salt: None,
                    is_bigram: false,
                    medium: Some("GPU".into()),
                },
            );
        }

        let passthrough_profile = || crate::workers::EngineProfile {
            openai: Some(Arc::new(OpenAiSettings {
                return_output_ids: true,
                completion_template: Some("raw".into()),
                ..Default::default()
            })),
            ..crate::workers::WireProtocol::default().into()
        };
        for url in [&base_url, &lora_url] {
            ctx.registry
                .add_with_cb(
                    crate::discovery::WorkerSpec {
                        id: WorkerId(url.clone()),
                        url: url.clone(),
                        mode: WorkerMode::Plain,
                        model_ids: vec![model_id.clone()],
                        ..Default::default()
                    },
                    None,
                    passthrough_profile(),
                )
                .unwrap();
        }
        let oracle = BlockSizeOracle::new();
        oracle.try_set(1).unwrap();
        ctx.policies =
            Arc::new(build_registry(&ctx.config, Arc::clone(&tree), Arc::clone(&oracle)).unwrap());
        ctx.radix_tree_prefix_provider =
            Some(RadixTreePrefixProvider::new(tree, Arc::clone(&oracle)));
        ctx.block_size_oracle = oracle;

        let base_reg = ctx.registry.get(&WorkerId(base_url.clone())).unwrap();
        let lora_reg = ctx.registry.get(&WorkerId(lora_url.clone())).unwrap();
        let router = build_router(Arc::new(ctx));

        let set_load = |active: &AtomicUsize, value: usize| active.store(value, Ordering::Relaxed);
        for (uri, body, expected_is_lora) in [
            (
                CHAT_PATH,
                json!({"model": COLON_MODEL, "messages": messages}),
                false,
            ),
            (
                CHAT_PATH,
                json!({"model": "short", "messages": messages}),
                false,
            ),
            (
                CHAT_PATH,
                json!({"model": format!("{COLON_MODEL}:adapter-a"), "messages": messages}),
                true,
            ),
            (
                CHAT_PATH,
                json!({"model": COLON_MODEL, "messages": messages, "lora_path": ["adapter-a"]}),
                true,
            ),
            (
                CHAT_PATH,
                json!({"model": format!("{COLON_MODEL}:"), "messages": messages, "lora_path": "adapter-a"}),
                true,
            ),
            (
                COMPLETIONS_PATH,
                json!({"model": COLON_MODEL, "prompt": comp_prompt}),
                false,
            ),
            (
                COMPLETIONS_PATH,
                json!({"model": format!("{COLON_MODEL}:adapter-a"), "prompt": comp_prompt}),
                true,
            ),
            (
                EMBEDDINGS_PATH,
                json!({"model": COLON_MODEL, "input": chat_ids}),
                false,
            ),
            (
                EMBEDDINGS_PATH,
                json!({"model": format!("{COLON_MODEL}:adapter-a"), "input": chat_ids}),
                true,
            ),
        ] {
            *base_hits.lock().unwrap() = 0;
            *lora_hits.lock().unwrap() = 0;
            // Bias PowerOfTwo's miss fallback toward the wrong worker so a
            // cache miss deterministically fails rather than passing by luck.
            set_load(&base_reg.active_requests, usize::from(!expected_is_lora));
            set_load(&lora_reg.active_requests, usize::from(expected_is_lora));

            let response = router
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::to_vec(&body).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{uri} {body}");
            let (expected_hits, other_hits) = if expected_is_lora {
                (*lora_hits.lock().unwrap(), *base_hits.lock().unwrap())
            } else {
                (*base_hits.lock().unwrap(), *lora_hits.lock().unwrap())
            };
            assert_eq!(
                (expected_hits, other_hits),
                (1, 0),
                "expected cache hit on {} for {uri} {body}",
                if expected_is_lora { "lora" } else { "base" }
            );
        }
    }
}
