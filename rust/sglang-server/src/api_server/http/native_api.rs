//! The native SGLang data-plane endpoints: `/generate` (submit a request, then
//! either fold decode frames to one unary JSON response or relay them as SSE
//! `data: {json}` … `[DONE]`, byte-compatible with Python
//! `http_server.generate_request`) and `/health` + `/health_generate` (which
//! round-trip a 1-token generate probe). Frame shaping (`meta_info`, logprob
//! tuples, cumulative vs incremental streams) lives here; submission and
//! request lifetime belong to the shared [`crate::api_server::handlers::CoreHandle`].

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::app::AppState;
use super::auth::DeclaredRoute;
use super::generate_body_hook::{DeferredRefusal, MmRequestContext};
use super::generate_hook::{
    GenerateFrameHook, GenerateFrameInfo, GenerateFrameKeys, GenerateHook, GenerateTerminal,
};
use super::pre_generate::HeldGeneration;
use super::request_headers::{apply_header_overrides, prefill_received_ts};
use crate::api_server::core::flat_top_logprobs::{self, FrameKeys, TopLogprobKeys};
use crate::api_server::core::{
    CoreError, CoreEvent, CoreOutput, HealthStatus, RawBody, ReceivedAs,
    STREAM_INVALID_REQUEST_ERROR,
};
use crate::api_server::handlers::{CoreCall, PendingGeneration, recv_indexed};
use crate::message::finish_reason::{AbortReason, FinishKind, FinishReason};
#[cfg(test)]
use crate::message::ids::Rid;
#[cfg(test)]
use crate::message::request::GenerationPolicy;
use crate::message::request::{FlatTopLogprobs, GenerateRequest, ReceivedBody, into_requests};
use crate::message::response::{CustomizedInfo, RequestStats};
use crate::message::wire::{ClientMaxNewTokens, clear_remaining_context, merge_preferred_sampling};
use crate::utils::{
    environ,
    response::{error_response, error_value, sse_error_response, sse_response},
};
use axum::{
    Extension, Json, Router,
    extract::State,
    extract::rejection::JsonRejection,
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::{IntoResponse, Response, sse::Event},
    routing::{get, post},
};
use sglang_api_types::api::v1 as api;

/// API-local timing for one request.
///
/// Python records time-to-first-token on the first output batch and end-to-end
/// latency when that request finishes. Keep both measurements here even though
/// `/generate` currently exposes only `e2e_latency`; this avoids putting
/// API-only timestamps onto scheduler messages.
#[derive(Clone, Debug)]
pub(super) struct RequestTiming {
    // TODO: Move request lifecycle timing into a dedicated tracing/metrics
    // module and align its design with Python's APIServerReqTimeStats.
    created_at: Instant,
    time_to_first_token: Option<Duration>,
    e2e_latency: Option<Duration>,
}

impl RequestTiming {
    pub(super) fn new() -> Self {
        Self::starting_at(Instant::now())
    }

    fn starting_at(created_at: Instant) -> Self {
        Self {
            created_at,
            time_to_first_token: None,
            e2e_latency: None,
        }
    }

    fn observe_first_output(&mut self) {
        self.time_to_first_token
            .get_or_insert_with(|| self.created_at.elapsed());
    }

    fn finish(&mut self) {
        self.e2e_latency
            .get_or_insert_with(|| self.created_at.elapsed());
    }

    /// The terminal output arrived; when no output came before it, it is
    /// also the first, at the same instant: Python's TokenizerManager reuses
    /// the first output's arrival time as the finish time, so a request that
    /// finishes in its first output has no decode interval.
    fn observe_terminal_output(&mut self) {
        let now = self.created_at.elapsed();
        self.time_to_first_token.get_or_insert(now);
        self.e2e_latency.get_or_insert(now);
    }

    fn terminal_latencies(&self) -> Option<(Duration, Duration)> {
        Some((self.time_to_first_token?, self.e2e_latency?))
    }

    /// First output to terminal output, once the request finished.
    fn decode_latency(&self) -> Option<Duration> {
        let (time_to_first_token, e2e_latency) = self.terminal_latencies()?;
        Some(e2e_latency.saturating_sub(time_to_first_token))
    }
}

/// API-local state for one request: its timing, its `customized_info` as its
/// frames report it, and the annotator a model package's [`GenerateHook`]
/// started for it.
pub(super) struct RequestState {
    timing: RequestTiming,
    /// The scheduler's decode latency, sent for a finished non-streaming
    /// request: this frontend sees that request's first output only up to
    /// `SGLANG_FORCE_STREAM_INTERVAL` tokens late, not when its first token
    /// was sampled.
    scheduler_decode_latency: Option<Duration>,
    /// Metrics are on, so the terminal frame reports the decode throughput
    /// after the scheduler's request stats, as Python's TokenizerManager does.
    report_decode_throughput: bool,
    /// The output token logprobs the request has returned so far, for the
    /// hook's terminal view.
    output_token_logprobs: usize,
    customized_info: CustomizedInfoState,
    hook: Option<RequestHook>,
    /// The top-logprob keys outside the schema it reports, for a request that
    /// asked for top logprobs.
    top_logprobs: Option<TopLogprobKeys>,
}

/// A request's annotator, with the hook that started it.
struct RequestHook {
    hook: Arc<dyn GenerateHook>,
    frames: Box<dyn GenerateFrameHook>,
}

impl RequestState {
    pub(super) fn new(
        state: &AppState,
        request: &GenerateRequest,
        headers: &HeaderMap,
        client_sampling_params: Option<&serde_json::Map<String, serde_json::Value>>,
        timing: RequestTiming,
    ) -> Self {
        Self {
            timing,
            scheduler_decode_latency: None,
            report_decode_throughput: state.server_args.metrics.is_some(),
            output_token_logprobs: 0,
            customized_info: CustomizedInfoState::default(),
            hook: state.generate_hook.as_ref().map(|hook| RequestHook {
                hook: hook.clone(),
                frames: hook.start(request, headers, client_sampling_params),
            }),
            top_logprobs: TopLogprobKeys::new(
                request.return_logprob,
                request.top_logprobs_num,
                request.flat_top_logprobs,
            ),
        }
    }

    /// Note one of the request's outputs as it arrives, taking its
    /// `customized_info`.
    fn observe(&mut self, output: &mut CoreOutput) {
        self.timing.observe_first_output();
        self.customized_info.observe(output.take_customized_info());
        self.count_output_token_logprobs(output);
        if let Some(keys) = &mut self.top_logprobs {
            keys.observe(output);
        }
    }

    fn finish(&mut self, terminal: &mut CoreOutput) {
        self.customized_info
            .observe(terminal.take_customized_info());
        self.timing.observe_terminal_output();
        self.scheduler_decode_latency = terminal.scheduler_decode_latency();
        self.count_output_token_logprobs(terminal);
        if let Some(keys) = &mut self.top_logprobs {
            keys.observe(terminal);
        }
    }

    fn count_output_token_logprobs(&mut self, delta: &CoreOutput) {
        if let Some(extras) = delta.extras.as_deref() {
            self.output_token_logprobs += extras.out_lp_val.len();
        }
    }

    fn fail(&mut self, error: &CoreError) {
        self.timing.finish();
        if let Some(RequestHook { frames, .. }) = &mut self.hook {
            frames.failed(error.http_status(), &error.to_string());
        }
    }

    /// From the first token to the terminal output, as Python's
    /// TokenizerManager measures it: the scheduler's measure when it sent one,
    /// else this frontend's first and terminal outputs.
    fn decode_latency(&self) -> Option<Duration> {
        self.scheduler_decode_latency
            .or_else(|| self.timing.decode_latency())
    }

    /// One frame as the client receives it, from `output`: the request's
    /// cumulative output, or one step's delta in an incremental stream. The
    /// schema's keys, then a finished request's stats, then the
    /// `customized_info` keys it reports, then the hook's keys.
    fn frame(
        &mut self,
        mut output: CoreOutput,
        mode: FrameMode,
        id: &str,
        index: Option<u32>,
        e2e_latency: Option<f64>,
    ) -> NativeFrame {
        let finished = output.finish_reason.is_some();
        let decode_latency = if finished {
            self.decode_latency()
        } else {
            None
        };
        let mut request_stats = output.take_request_stats();
        if self.report_decode_throughput
            && let Some(RequestStats(stats)) = request_stats.as_mut()
            && let Some(throughput) = decode_throughput(decode_latency, output.completion_tokens)
        {
            stats.insert("decode_throughput".into(), throughput.into());
        }
        let mut logprob_keys = self
            .top_logprobs
            .as_ref()
            .and_then(|keys| keys.frame(&mut output, finished));
        let frame = output.frame(id, index, e2e_latency);
        let mut keys = None;
        if let Some(RequestHook { frames, .. }) = &mut self.hook {
            let new_values = self.customized_info.new_values(mode);
            let info = GenerateFrameInfo {
                finished,
                decode_latency,
                customized_info: &new_values,
            };
            let mut added = GenerateFrameKeys::default();
            frames.annotate(&info, &mut added);
            keys = Some(Box::new(added));
        }
        let hook = self.hook.as_ref().map(|request| &request.hook);
        let hook_keys = keys.as_deref().map(|keys| &keys.meta_info);
        let stats_keys = request_stats.as_ref().map(|RequestStats(stats)| stats);
        let customized_info = self.customized_info.report(mode, |key| {
            if hook.is_some_and(|hook| hook.consumes_customized_info_key(key)) {
                return false;
            }
            let repeated = SCHEMA_META_INFO_KEYS.contains(&key)
                || logprob_keys.is_some() && flat_top_logprobs::KEYS.contains(&key)
                || stats_keys.is_some_and(|stats| stats.contains_key(key))
                || hook_keys.is_some_and(|keys| keys.contains_key(key));
            if repeated && !REPEATED_KEY_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    key,
                    "a customized_info key repeats one meta_info already has; frames keep the other"
                );
            }
            !repeated
        });
        if let Some(logprobs) = &mut logprob_keys {
            logprobs.retain_prompt_columns(|key| {
                !SCHEMA_META_INFO_KEYS.contains(&key)
                    && !stats_keys.is_some_and(|stats| stats.contains_key(key))
                    && !hook_keys.is_some_and(|keys| keys.contains_key(key))
                    && !self
                        .customized_info
                        .0
                        .iter()
                        .any(|state| state.key.as_ref() == key)
            });
        }
        if finished
            && let (Some(RequestHook { frames, .. }), Some(meta_info)) =
                (&mut self.hook, frame.meta_info.as_ref())
        {
            frames.finished(&GenerateTerminal {
                meta_info,
                request_stats: request_stats.as_ref().map(|RequestStats(stats)| stats),
                decode_latency,
                output_token_logprobs: self.output_token_logprobs,
            });
        }
        NativeFrame {
            frame,
            logprob_keys,
            request_stats,
            customized_info,
            keys,
        }
    }
}

/// Python's `get_decode_throughput`: one over the time per output token after
/// the first, for a request with more than one and a positive decode latency.
fn decode_throughput(decode_latency: Option<Duration>, completion_tokens: u64) -> Option<f64> {
    let decode_latency = decode_latency?.as_secs_f64();
    (completion_tokens > 1 && decode_latency > 0.0)
        .then(|| 1.0 / (decode_latency / (completion_tokens - 1) as f64))
}

/// The keys `api::GenerateMetaInfo` writes. A `customized_info` key of the
/// same name gives way (Python would overwrite them with it).
const SCHEMA_META_INFO_KEYS: &[&str] = &[
    "id",
    "prompt_tokens",
    "completion_tokens",
    "finish_reason",
    "output_token_logprobs",
    "input_token_logprobs",
    "output_top_logprobs",
    "input_top_logprobs",
    "output_token_ids_logprobs",
    "input_token_ids_logprobs",
    "hidden_states",
    "e2e_latency",
    "cached_tokens",
    "reasoning_tokens",
    "output_token_logprobs_length",
    "weight_version",
    "weight_versions",
    "image_tokens",
    "audio_tokens",
    "video_tokens",
    "cached_tokens_details",
    "dp_rank",
];

/// A repeated key has been logged once.
static REPEATED_KEY_WARNED: AtomicBool = AtomicBool::new(false);

/// How a frame reports `customized_info`, following Python's TokenizerManager.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameMode {
    /// A unary response's one frame: the keys its terminal output carried,
    /// with all their values.
    Unary,
    /// A cumulative stream's frame: every key the request has surfaced so far,
    /// with all its values, whether or not the frame's latest output carried
    /// it.
    Cumulative,
    /// An incremental stream's frame: the keys its latest output carried, with
    /// that output's values.
    Incremental,
}

/// A request's `customized_info` as its frames report it, which is how
/// Python's TokenizerManager reports it. A key surfaces once an output carries
/// it and the frame accepts it (not one a hook consumes); after that a
/// cumulative frame re-reports it, while an incremental frame or a unary
/// response reports only the keys its latest output carried. A hook sees each
/// value once, on the first frame that shows its key after it arrives.
#[derive(Debug, Default)]
struct CustomizedInfoState(Vec<KeyState>);

#[derive(Debug)]
struct KeyState {
    key: Arc<str>,
    /// The values since the last frame that showed the key.
    new: Vec<serde_json::Value>,
    /// The ones earlier frames reported, for a cumulative frame. Kept only
    /// for a key the frames report (not one the hook consumes); shared, so a
    /// frame does not copy them.
    reported: Arc<Vec<serde_json::Value>>,
    /// The latest output carried the key.
    latest: bool,
}

impl CustomizedInfoState {
    fn observe(&mut self, info: CustomizedInfo) {
        for key in &mut self.0 {
            key.latest = false;
        }
        for (key, mut values) in info {
            match self.0.iter_mut().find(|state| state.key == key) {
                Some(state) => {
                    state.new.append(&mut values);
                    state.latest = true;
                }
                None => self.0.push(KeyState {
                    key,
                    new: values,
                    reported: Arc::default(),
                    latest: true,
                }),
            }
        }
    }

    /// The keys the next frame shows a hook, with the values new to it: in a
    /// cumulative stream every key so far, otherwise the latest output's.
    fn new_values(&self, mode: FrameMode) -> Vec<(&str, &[serde_json::Value])> {
        self.0
            .iter()
            .filter(|state| mode == FrameMode::Cumulative || state.latest)
            .map(|state| (&*state.key, state.new.as_slice()))
            .collect()
    }

    /// The frame's report: each key `report` accepts, of every key so far in
    /// a cumulative frame or of the latest output's otherwise, with its values
    /// so far or, in an incremental frame, the new ones. The new values are
    /// then shown.
    fn report(
        &mut self,
        mode: FrameMode,
        mut report: impl FnMut(&str) -> bool,
    ) -> ReportedCustomizedInfo {
        let mut reported = Vec::new();
        for state in self
            .0
            .iter_mut()
            .filter(|state| mode == FrameMode::Cumulative || state.latest)
        {
            let new = std::mem::take(&mut state.new);
            if !report(&state.key) {
                continue;
            }
            let values = if mode == FrameMode::Incremental {
                Arc::new(new)
            } else {
                if state.reported.is_empty() {
                    state.reported = Arc::new(new);
                } else {
                    Arc::make_mut(&mut state.reported).extend(new);
                }
                state.reported.clone()
            };
            reported.push((state.key.clone(), values));
        }
        ReportedCustomizedInfo(reported)
    }
}

/// The `customized_info` keys one frame's `meta_info` reports, with their
/// values.
#[derive(Debug, Default)]
struct ReportedCustomizedInfo(Vec<(Arc<str>, Arc<Vec<serde_json::Value>>)>);

impl serde::Serialize for ReportedCustomizedInfo {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(key, values)| (&**key, &**values)))
    }
}

/// One native `/generate` frame: the `api.v1` frame, then in its `meta_info`
/// the top-logprob keys outside the schema, a finished request's stats, the
/// request's `customized_info` keys and the keys a model package's hook added.
#[derive(Debug)]
pub(super) struct NativeFrame {
    frame: api::GenerateResponse,
    logprob_keys: Option<FrameKeys>,
    request_stats: Option<RequestStats>,
    customized_info: ReportedCustomizedInfo,
    keys: Option<Box<GenerateFrameKeys>>,
}

impl serde::Serialize for NativeFrame {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap; // codespell:ignore ser

        /// A schema object's keys, then the added ones.
        #[derive(serde::Serialize)]
        struct WithKeys<'a, T> {
            #[serde(flatten)]
            schema: &'a T,
            #[serde(flatten)]
            logprob_keys: Option<&'a FrameKeys>,
            #[serde(flatten)]
            request_stats: Option<&'a RequestStats>,
            #[serde(flatten)]
            customized_info: &'a ReportedCustomizedInfo,
            #[serde(flatten)]
            added: &'a serde_json::Map<String, serde_json::Value>,
        }

        if self.logprob_keys.is_none()
            && self.request_stats.is_none()
            && self.keys.is_none()
            && self.customized_info.0.is_empty()
        {
            return self.frame.serialize(serializer);
        }
        let no_keys = GenerateFrameKeys::default();
        let keys = self.keys.as_deref().unwrap_or(&no_keys);
        // `GenerateResponse`'s generated serializer, key for key, with the
        // added keys in `meta_info` and after the frame's own. Destructured
        // whole so a field the schema gains fails to compile here until it is
        // written.
        let api::GenerateResponse {
            text,
            meta_info,
            output_ids,
            index,
            prompt_token_ids,
        } = &self.frame;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("text", text)?;
        if let Some(meta_info) = meta_info {
            let meta_info = WithKeys {
                schema: meta_info,
                logprob_keys: self.logprob_keys.as_ref(),
                request_stats: self.request_stats.as_ref(),
                customized_info: &self.customized_info,
                added: &keys.meta_info,
            };
            map.serialize_entry("meta_info", &meta_info)?;
        }
        if let Some(output_ids) = output_ids {
            map.serialize_entry("output_ids", output_ids)?;
        }
        if let Some(index) = index {
            map.serialize_entry("index", index)?;
        }
        if let Some(prompt_token_ids) = prompt_token_ids {
            map.serialize_entry("prompt_token_ids", prompt_token_ids)?;
        }
        for (key, value) in &keys.frame {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

/// The routes this module owns, mounted by `api_server::serve`.
pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        // Python takes PUT as well as POST, with the same handler.
        .declared_route("/generate", post(generate).put(generate))
        .merge(health_routes())
}

/// native api error response: unary → `code` plus the JSON `body`,
/// streaming → 200 with one SSE error frame + `[DONE]`. A message-only error
/// is a request the handler refused before it reached the core, which Python
/// raises as a `ValueError`, so its stream frame is `invalid_request_error`
/// and not retryable (see [`CoreError::stream_error`]).
pub(super) fn native_error(code: StatusCode, message: &str, stream: bool) -> Response {
    if !stream {
        return error_response(code, error_value(code.as_u16(), message), false);
    }
    let body = api::ErrorBody {
        message: message.to_owned(),
        code: u32::from(code.as_u16()),
        r#type: Some(STREAM_INVALID_REQUEST_ERROR.to_owned()),
        retryable: Some(false),
    };
    sse_error_response(serde_json::json!({ "error": body }))
}

fn native_core_error(error: CoreError, stream: bool) -> Response {
    match (&error, stream) {
        (CoreError::Rejected(_), false) => unary_error_response(error),
        (_, false) => native_error(error.http_status(), &error.to_string(), false),
        (_, true) => sse_error_response(
            match abort_reason_of_error(&error)
                .and_then(|abort| abort_error_frame_from_reason(abort, None))
            {
                Some(frame) => frame.into(),
                None => {
                    serde_json::to_value(error.stream_error(None)).expect("an error item is JSON")
                }
            },
        ),
    }
}

/// A unary `/generate` failure: [`error_item`] with the failure's status.
/// An abort, a processor's before dispatch or the scheduler's after it,
/// also carries its fields as a [`RejectedAbort`] extension.
fn unary_error_response(error: CoreError) -> Response {
    let status = error.http_status();
    let mut response = (status, Json(error_item(&error))).into_response();
    if let Some(abort) = abort_reason_of_error(&error) {
        response.extensions_mut().insert(RejectedAbort {
            status,
            err_type: abort.err_type.clone(),
            message: error.to_string(),
            extra: abort.extra.clone(),
        });
    }
    response
}

/// An abort on a unary native `/generate` response, as a response extension
/// for the layers outside: its status, `err_type`, message (naming the
/// client's rid for a scheduler abort) and any other keys it carried.
#[derive(Clone, Debug)]
pub struct RejectedAbort {
    pub status: StatusCode,
    pub err_type: Option<String>,
    pub message: String,
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn abort_reason(output: &CoreOutput) -> Option<&AbortReason> {
    match &output.finish_reason {
        Some(FinishReason::Known(FinishKind::Abort(abort))) => Some(abort),
        _ => None,
    }
}

/// The abort a failure carries: a processor's media failure, or a
/// scheduler abort that carried an error status.
fn abort_reason_of_error(error: &CoreError) -> Option<&AbortReason> {
    match error {
        CoreError::Rejected(abort) => Some(abort),
        CoreError::RuntimeRejected { output, .. } => abort_reason(output),
        _ => None,
    }
}

/// One unary `/generate` failure's body: the native error object, with an
/// abort's other keys after the native ones, which win.
fn error_item(error: &CoreError) -> GenerateItem {
    let item = error.item_error(None);
    let Some(abort) = abort_reason_of_error(error).filter(|abort| !abort.extra.is_empty()) else {
        return GenerateItem::Error(item);
    };
    let mut value = serde_json::to_value(item).expect("an error item is JSON");
    let object = value["error"]
        .as_object_mut()
        .expect("an error item has an error object");
    for (key, extra) in &abort.extra {
        object.entry(key).or_insert_with(|| extra.clone());
    }
    GenerateItem::ErrorJson(value)
}

/// One streamed `/generate` failure's `data` text: its abort's
/// `error_frame` where it sets one, else [`CoreError::stream_error`].
fn stream_error_json(error: &CoreError, index: Option<u32>) -> String {
    match abort_reason_of_error(error).and_then(|abort| abort_error_frame_from_reason(abort, index))
    {
        Some(frame) => json_string(&frame),
        None => json_string(&error.stream_error(index)),
    }
}

/// The frame a native stream ends on in place of an abort's terminal frame,
/// when the abort carries an `error_frame` (see
/// [`abort_error_frame_from_reason`]).
fn abort_error_frame(output: &CoreOutput, index: Option<u32>) -> Option<String> {
    abort_error_frame_from_reason(abort_reason(output)?, index).map(|frame| json_string(&frame))
}

/// An abort's `error_frame` as a native stream frame: that object, its
/// message the abort's own (which names the client's rid), as a unary
/// response's is.
fn abort_error_frame_from_reason(
    abort: &AbortReason,
    index: Option<u32>,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut error = abort.error_frame.clone()?;
    error.insert("message".into(), abort.client_message().into());
    let mut frame = serde_json::Map::new();
    frame.insert("error".into(), error.into());
    if let Some(index) = index {
        frame.insert("index".into(), index.into());
    }
    Some(frame)
}

/// Sent by the PD decode bootstrap heartbeat (`CommonKVManager` in Python), whose
/// 3 s timeout a generation probe on a busy prefill exceeds.
const BOOTSTRAP_HEARTBEAT_HEADER: &str = "x-sglang-bootstrap-heartbeat";

/// `/health` + `/health_generate`. Both env knobs are resolved ONCE here, at
/// router build (server startup) — changing them on a live process needs a
/// restart. The deep-probe handler is built once with
/// `SGLANG_HEALTH_CHECK_TIMEOUT` frozen in and serves `/health_generate`
/// always; `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` (default true, mirroring
/// Python) decides whether `/health` shares it or is a plain 200 once startup
/// warmup finishes and a multimodal model's MM processor is installed (routing
/// the request proves the frontend is up).
fn health_routes() -> Router<Arc<AppState>> {
    let timeout = std::time::Duration::from_secs(
        environ::env_i64("SGLANG_HEALTH_CHECK_TIMEOUT", 20).max(0) as u64,
    );
    let health = if environ::env_bool("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", true) {
        get(
            move |state: State<Arc<AppState>>, headers: HeaderMap| async move {
                if headers.contains_key(BOOTSTRAP_HEARTBEAT_HEADER) {
                    health_without_generation(state).await
                } else {
                    health_generate(state, timeout, false).await
                }
            },
        )
    } else {
        get(health_without_generation)
    };
    let probe = get(move |state: State<Arc<AppState>>| health_generate(state, timeout, true));
    Router::new()
        .declared_route("/health", health)
        .declared_route("/health_generate", probe)
}

async fn health_without_generation(State(state): State<Arc<AppState>>) -> Response {
    if state.core.is_serving() && !state.core.is_draining() && !state.core.thread_panicked() {
        StatusCode::OK.into_response()
    } else {
        StatusCode::SERVICE_UNAVAILABLE.into_response()
    }
}

/// `GET /health_generate` — deep health: confirm the scheduler → detok path is
/// producing output. 200 if the response heartbeat advances within `timeout`
/// (from `SGLANG_HEALTH_CHECK_TIMEOUT`, frozen at router build), else 503.
/// It also returns 503 until startup warmup completes, and once a runtime
/// thread has panicked. (`/health` uses the same handler when its env gate is
/// on, without `metadata_headers`.) A healthy `/health_generate` carries the
/// configured `health_generate_headers`.
///
/// Fires a pre-tokenized 1-token probe (`input_ids = [0]`, skips the tokenizer) so
/// an idle pipeline produces a frame, then watches the *global*
/// core response-activity counter (not the probe's own rid) — so a busy
/// server passes immediately and a backlog never false-503s (the analogue of
/// Python's `last_receive_tstamp`).
async fn health_generate(
    State(state): State<Arc<AppState>>,
    timeout: std::time::Duration,
    metadata_headers: bool,
) -> Response {
    match state.core.probe_health(timeout).await {
        Ok(HealthStatus::Healthy) => {
            let mut response = StatusCode::OK.into_response();
            if metadata_headers {
                // Validated at startup (`ServerArgs::validate`).
                for (name, value) in &state.server_args.health_generate_headers {
                    if let (Ok(name), Ok(value)) = (
                        HeaderName::from_bytes(name.as_bytes()),
                        HeaderValue::from_str(value),
                    ) {
                        response.headers_mut().insert(name, value);
                    }
                }
            }
            response
        }
        Ok(
            HealthStatus::NotReady
            | HealthStatus::Stalled
            | HealthStatus::ThreadPanicked
            | HealthStatus::Draining,
        ) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
        Err(CoreError::Unavailable) => native_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service unavailable",
            false,
        ),
        Err(error) => native_error(StatusCode::INTERNAL_SERVER_ERROR, &error.to_string(), false),
    }
}

/// `POST /generate` — the native generation endpoint. Splits the body
/// into per-request payloads (a scalar body → one, a list body → a batch) and
/// dispatches to the single or batch path; a malformed body is a 400 before
/// anything reaches the scheduler.
///
/// The body is extracted as a `Result` so a deserialization failure is answered
/// with **400** (Python's status for a bad request) carrying serde's field-level
/// message, instead of axum's default 422.
async fn generate(
    State(state): State<Arc<AppState>>,
    start: Option<Extension<crate::RequestStart>>,
    held: Option<Extension<HeldGeneration>>,
    ext: Option<Extension<crate::GenerateExt>>,
    headers: HeaderMap,
    mut request: axum::extract::Request,
) -> Response {
    let received_body = request.extensions_mut().remove::<ReceivedBody>();
    // A copy for the body hook, taken now because reading the body consumes
    // the request and needs its extensions (the body limit is one). Without
    // a hook, the outer layers' extensions are read here.
    let (extensions, refusal, context) = match state.generate_body_hook {
        Some(_) => (request.extensions().clone(), None, None),
        None => (
            http::Extensions::new(),
            request.extensions_mut().remove::<DeferredRefusal>(),
            request.extensions_mut().remove::<MmRequestContext>(),
        ),
    };
    let raw_body = match json_bytes(&state, request).await {
        Ok(raw_body) => raw_body,
        Err(rejection) => {
            return native_error(StatusCode::BAD_REQUEST, &rejection.body_text(), false);
        }
    };
    let started_at = start.map(|Extension(crate::RequestStart(at))| at);
    // Decoding a large body, and freeing its parse, is CPU work that would
    // stall every other request on this async worker, so they run on the
    // blocking pool; a body hook's additions count toward the size.
    let size = match &state.generate_body_hook {
        Some(hook) => raw_body
            .len()
            .saturating_add(hook.extra_bytes(&headers, &extensions)),
        None => raw_body.len(),
    };
    let (decoded, headers) = off_worker(size, {
        let state = state.clone();
        move || {
            let decoded = decode_body(&state, &headers, extensions, raw_body, started_at);
            (decoded, headers)
        }
    })
    .await;
    let DecodedBody {
        mut payloads,
        is_batch,
        client_sampling_params,
        received,
        hook_extensions,
    } = match decoded {
        Ok(decoded) => decoded,
        Err(response) => return *response,
    };
    // With a body hook, its copy holds the outer layers' extensions unless
    // the hook replaced or removed them.
    let (ext, refusal, context) = match hook_extensions {
        Some(mut extensions) => (
            extensions.remove::<crate::GenerateExt>(),
            extensions.remove::<DeferredRefusal>(),
            extensions.remove::<MmRequestContext>(),
        ),
        None => (ext.map(|Extension(ext)| ext), refusal, context),
    };
    if let Some(response) = refusal.and_then(|refusal| refusal.take()) {
        return response;
    }
    attach_ingress(&mut payloads, is_batch, received_body, context);
    let stream = payloads.first().is_some_and(|request| request.stream);
    if is_batch && ext.is_some() {
        // Per-request data names no item; setting it on a batch is the
        // layer's (or body hook's) bug, not the client's.
        let message = "a batch /generate body cannot carry a GenerateExt";
        tracing::error!(error = %message, "rejected request");
        return native_error(StatusCode::INTERNAL_SERVER_ERROR, message, stream);
    }
    // Python starts APIServerReqTimeStats after request normalization and before
    // tokenization / multimodal preprocessing / scheduler dispatch. Start at the
    // equivalent boundary: into_requests() has normalized the body, while prefetch
    // and every downstream stage are still ahead of us. An HTTP layer that did
    // some of that work before this handler ran set where it started.
    let timing = RequestTiming::starting_at(received.created_at());
    // Shared core admission performs media I/O (URL downloads, file reads)
    // on this async runtime before any request reaches the MM worker pool.
    if !is_batch {
        // `into_requests` guarantees exactly one payload for a non-batch body.
        let mut payload = payloads
            .into_iter()
            .next()
            .expect("into_requests yields >=1 payload");
        payload.ext = ext;
        let held = held
            .and_then(|Extension(held)| held.take())
            .map(|held| held.claim(&mut payload));
        let client_sampling_params = item_sampling_params(client_sampling_params.as_ref(), 0);
        let request = RequestState::new(&state, &payload, &headers, client_sampling_params, timing);
        generate_single(&state, payload, held, stream, request, received).await
    } else {
        let requests = payloads
            .iter()
            .map(|payload| {
                let client_sampling_params = item_sampling_params(
                    client_sampling_params.as_ref(),
                    payload.batch_item.unwrap_or(0),
                );
                RequestState::new(
                    &state,
                    payload,
                    &headers,
                    client_sampling_params,
                    timing.clone(),
                )
            })
            .collect();
        generate_batch(&state, payloads, stream, requests, received).await
    }
}

/// Hand a single request with media the body as received and the body
/// hook's MM context; any other request drops them here.
pub(super) fn attach_ingress(
    payloads: &mut [GenerateRequest],
    is_batch: bool,
    received_body: Option<ReceivedBody>,
    context: Option<MmRequestContext>,
) {
    if is_batch {
        return;
    }
    if let Some(mm) = payloads
        .first_mut()
        .and_then(|payload| payload.mm.as_deref_mut())
    {
        mm.ingress.received_body = received_body;
        mm.ingress.context = context.map(|MmRequestContext(context)| context);
    }
}

/// The body's flat top-logprob flags, each read as Python reads a bool field
/// it only tests: by truthiness.
fn flat_top_logprobs_of(body: &serde_json::Value) -> FlatTopLogprobs {
    let set = |key| body.get(key).is_some_and(python_truthy);
    FlatTopLogprobs {
        prompt: set("return_flat_raw_top_logprobs"),
        output: set("return_flat_raw_output_top_logprobs"),
        b64: set("return_flat_raw_top_logprobs_b64"),
    }
}

/// Python's `bool()` of a JSON value.
fn python_truthy(value: &serde_json::Value) -> bool {
    use serde_json::Value;
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// Whether Python reads `sampling_logprobs_mode` as set: any value but `null`,
/// or for a batch of `n` prompts a list naming a mode for one of them (Python
/// reads no entry past them; an empty list is set, being no per-prompt list).
fn sampling_logprobs_mode_set(mode: &serde_json::Value, batch: Option<usize>) -> bool {
    match (mode, batch) {
        (serde_json::Value::Null, _) => false,
        (serde_json::Value::Array(modes), Some(n)) => {
            modes.is_empty() || modes.iter().take(n).any(|mode| !mode.is_null())
        }
        _ => true,
    }
}

// A top-level `null` or `-1` is unset; anything else is set,
// including a batch's list unless it holds `n` entries that are all `-1`.
fn bidir_prefix_len_set(len: &serde_json::Value, batch: Option<usize>) -> bool {
    match (len, batch) {
        (serde_json::Value::Array(lens), Some(n)) => {
            lens.len() != n || lens.iter().any(|len| len.as_i64() != Some(-1))
        }
        _ => !len.is_null() && len.as_i64() != Some(-1),
    }
}

/// Batch item `item`'s share of the `sampling_params` the client sent: the
/// object itself, or the item's entry of a list.
fn item_sampling_params(
    sent: Option<&serde_json::Value>,
    item: usize,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    match sent? {
        serde_json::Value::Array(items) => items.get(item)?.as_object(),
        sent => sent.as_object(),
    }
}

/// The largest `/generate` body decoded inline on the async worker; a smaller
/// one is not worth a hop to the blocking pool.
const INLINE_MAX_BYTES: usize = 64 << 10;

/// `work`'s result, computed on the blocking pool for a body of more than
/// [`INLINE_MAX_BYTES`].
async fn off_worker<T: Send + 'static>(
    bytes: usize,
    work: impl FnOnce() -> T + Send + 'static,
) -> T {
    if bytes <= INLINE_MAX_BYTES {
        return work();
    }
    match tokio::task::spawn_blocking(work).await {
        Ok(value) => value,
        // `work` panicked, which carries on here as it would have inline; or
        // the runtime is shutting down and dropped it unrun, as it is
        // dropping this request.
        Err(error) => std::panic::resume_unwind(match error.try_into_panic() {
            Ok(panic) => panic,
            Err(error) => Box::new(error.to_string()),
        }),
    }
}

/// A `/generate` body decoded into what the handler submits.
struct DecodedBody {
    payloads: Vec<GenerateRequest>,
    is_batch: bool,
    /// What the client sent as `sampling_params` (an object, or one per batch
    /// item), for a package's generate hook: before the body hook's edits and
    /// anything filled in beneath it.
    client_sampling_params: Option<serde_json::Value>,
    received: ReceivedAs,
    /// The request's extensions as the body hook left them, when one ran.
    hook_extensions: Option<http::Extensions>,
}

/// [`generate`]'s synchronous part: parse `raw_body`, apply the header
/// overrides and the body hook, snapshot it for the request log and decode it
/// into its requests. The parse is dropped here. An error is the response to
/// answer with, in the stream shape once the body's `stream` flag is known.
fn decode_body(
    state: &AppState,
    headers: &HeaderMap,
    mut extensions: http::Extensions,
    raw_body: bytes::Bytes,
    started_at: Option<Instant>,
) -> Result<DecodedBody, Box<Response>> {
    let refuse =
        |code: StatusCode, message: &str, stream| Box::new(native_error(code, message, stream));
    let mut body = match Json::<serde_json::Value>::from_bytes(&raw_body) {
        Ok(Json(body)) => body,
        // A body that fails to parse has no readable `stream` flag, so this one
        // can only answer unary -- as Python's does (FastAPI rejects before its
        // handler runs).
        Err(rejection) => {
            return Err(refuse(
                StatusCode::BAD_REQUEST,
                &rejection.body_text(),
                false,
            ));
        }
    };
    let (overrides, prefill_received_ts) = if state.server_args.enable_request_header_overrides {
        match apply_header_overrides(&mut body, headers)
            .and_then(|applied| Ok((Some(applied), prefill_received_ts(headers)?)))
        {
            Ok(read) => read,
            Err(error) => return Err(refuse(StatusCode::BAD_REQUEST, &error, false)),
        }
    } else {
        (None, None)
    };
    let client_sampling_params = state
        .generate_hook
        .as_ref()
        .and_then(|_| body.get("sampling_params").cloned());
    let hook_extensions = match &state.generate_body_hook {
        Some(hook) => {
            hook.prepare(&mut body, headers, &mut extensions)
                .map_err(Box::new)?;
            Some(extensions)
        }
        None => None,
    };
    // The request log and crash dump show the body without the defaults
    // merged below (those go into a copy, as Python does): the log with the
    // body hook's edits, the dump as received unless the hook asked for the
    // body as served (`None` has the dump serialize `body`, which already
    // holds the overrides).
    let record_served = hook_extensions
        .as_ref()
        .is_some_and(|extensions| extensions.get::<crate::RecordServedBody>().is_some());
    let raw_body = (!record_served).then(|| RawBody {
        bytes: raw_body,
        overrides,
    });
    let received = ReceivedAs::Body {
        snapshot: state.core.snapshot_body(&body, raw_body, headers),
        started_at,
    };
    let (mut payloads, is_batch) = generate_requests(state, body)
        .map_err(|(code, message, stream)| refuse(code, &message, stream))?;
    for payload in &mut payloads {
        payload.prefill_received_ts = prefill_received_ts;
    }
    Ok(DecodedBody {
        payloads,
        is_batch,
        client_sampling_params,
        received,
        hook_extensions,
    })
}

/// The body's bytes after the checks axum's `Json<Value>` makes before it
/// parses (the same content-type check, body limit and rejections). A crash
/// dump keeps them as they came rather than serializing the body again.
async fn json_bytes<S: Send + Sync>(
    state: &S,
    request: axum::extract::Request,
) -> Result<bytes::Bytes, JsonRejection> {
    use axum::extract::FromRequest;

    if !json_content_type(request.headers()) {
        return Err(axum::extract::rejection::MissingJsonContentType::default().into());
    }
    Ok(bytes::Bytes::from_request(request, state).await?)
}

/// axum's `Json` content-type rule: `application/json` or `application/*+json`.
fn json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<mime::Mime>().ok())
        .is_some_and(|mime| {
            mime.type_() == "application"
                && (mime.subtype() == "json" || mime.suffix().is_some_and(|name| name == "json"))
        })
}

/// Decode a `/generate` body under the launch-time defaults into its requests and
/// whether it is a batch; an error carries the body's `stream` flag once known.
pub(super) fn generate_requests(
    state: &AppState,
    mut body: serde_json::Value,
) -> Result<(Vec<GenerateRequest>, bool), (StatusCode, String, bool)> {
    // Read before the fills below: only a `max_new_tokens` the client sent is
    // checked against the context window.
    let client_max_new_tokens = ClientMaxNewTokens::of_json(&body);
    // Launch-time preferred sampling params fill in beneath the request's own
    // keys before decoding, so an explicit request value (even a default or
    // null) wins: Python TokenizerManager's precedence.
    if let Some(preferred) = &state.server_args.preferred_sampling_params
        && let Err(error) = merge_preferred_sampling(&mut body, &preferred.0)
    {
        return Err((StatusCode::INTERNAL_SERVER_ERROR, error, false));
    }
    // Beneath both, the launch-time default for an omitted `max_new_tokens`.
    let default_max_new_tokens = serde_json::json!({
        "max_new_tokens": state.server_args.default_max_new_tokens,
    });
    if let Err(error) = merge_preferred_sampling(&mut body, &default_max_new_tokens) {
        return Err((StatusCode::INTERNAL_SERVER_ERROR, error, false));
    }
    // Outside the schema, so decoding drops them; checked below.
    let sampling_logprobs_mode = body.get("sampling_logprobs_mode").cloned();
    let bidir_prefix_len = body.get("bidir_prefix_len").cloned();
    let flat_top_logprobs = flat_top_logprobs_of(&body);
    let refused = crate::message::request::check_refused_body_fields(&body);
    // The schema (sglang_api_types) is the contract: decode errors carry
    // serde's field-level text, as Python's 400s do.
    let mut body: api::GenerateRequest = match serde_json::from_value(body) {
        Ok(body) => body,
        Err(error) => return Err((StatusCode::BAD_REQUEST, error.to_string(), false)),
    };
    clear_remaining_context(body.sampling_params.as_mut(), &client_max_new_tokens);
    let stream = body.stream.unwrap_or(false);
    // Fan `text`/`input_ids`/`sampling_params` (scalar or list) into per-request
    // payloads, one per sample. `is_batch` = list form or `n > 1` -> the response
    // is a JSON array.
    // Request normalization only returns validation failures.
    let (mut requests, is_batch) = refused
        .and_then(|()| into_requests(body, &state.generation_policy))
        .map_err(|e| {
            tracing::warn!(error = %e, "rejected request");
            (StatusCode::BAD_REQUEST, e.to_string(), stream)
        })?;
    // Python refuses a mode without `return_sampling_mask=true`, and
    // `into_requests` refused the mask.
    let prompts = requests.last().and_then(|request| request.batch_item);
    let batch = prompts.map(|last| last + 1);
    if sampling_logprobs_mode.is_some_and(|mode| sampling_logprobs_mode_set(&mode, batch)) {
        let message = "sampling_logprobs_mode can only be set when return_sampling_mask=true.";
        tracing::warn!(error = %message, "rejected request");
        return Err((StatusCode::BAD_REQUEST, message.into(), stream));
    }
    // Python acts on the boundary; dropped, the request would be served causally.
    if bidir_prefix_len.is_some_and(|len| bidir_prefix_len_set(&len, batch)) {
        let message = "bidir_prefix_len is not supported by the Rust server";
        tracing::warn!(error = %message, "rejected request");
        return Err((StatusCode::BAD_REQUEST, message.into(), stream));
    }
    // `GenerateReqInput._validate_inputs`.
    let FlatTopLogprobs {
        prompt,
        output,
        b64,
    } = flat_top_logprobs;
    let flat_refusal = if output && stream {
        Some(
            "return_flat_raw_output_top_logprobs is only set on the finished response and does \
             not support stream=True.",
        )
    } else if b64 && !(prompt || output) {
        Some(
            "return_flat_raw_top_logprobs_b64 requires return_flat_raw_top_logprobs or \
             return_flat_raw_output_top_logprobs.",
        )
    } else {
        None
    };
    if let Some(message) = flat_refusal {
        tracing::warn!(error = %message, "rejected request");
        return Err((StatusCode::BAD_REQUEST, message.into(), stream));
    }
    for request in &mut requests {
        request.flat_top_logprobs = flat_top_logprobs;
    }
    client_max_new_tokens.mark(&mut requests);
    Ok((requests, is_batch))
}

/// A single (non-batched) `/generate`: submit one request, then either stream its
/// SSE frames or fold to one unary response.
async fn generate_single(
    state: &AppState,
    req: GenerateRequest,
    held: Option<PendingGeneration>,
    stream: bool,
    mut request: RequestState,
    received: ReceivedAs,
) -> Response {
    // `return_text_in_logprobs` is decoded on the detok shard into `*_txt`, so
    // the frame builder just reads them — no tokenizer needed here.
    let call = match held {
        Some(held) => state.core.generate_pending(req, received, held).await,
        None => state.core.generate(req, received).await,
    };
    let mut call = match call {
        Ok(call) => call,
        // Refused before admission: the hook sees the failure the client gets.
        Err(error) => {
            request.fail(&error);
            return native_core_error(error, stream);
        }
    };
    let rid = call.public_id().to_owned();
    // Cumulative frames (SGLang default) vs per-step deltas.
    let incremental = state.server_args.incremental_streaming_output;

    if stream {
        // A single request is a 1-element batch without the `index` field — reuse
        // the same stream so the frame/abort/truncation logic lives in one place.
        use futures::StreamExt;
        let s = generation_event_stream(vec![(call, request)], incremental, false)
            .map(|data| Ok::<_, Infallible>(Event::default().data(data)));
        sse_response(s)
    } else {
        // Unary: fold to the terminal and respond once. `CoreCall` disarms
        // itself on a terminal item; truncation leaves it armed for drop cleanup.
        let frame = match drain_unary_frame(&mut call, &rid, request).await {
            Ok(frame) => GenerateItem::Frame(Box::new(frame)),
            Err(error) => return unary_error_response(error),
        };
        if frame.has_prompt_rows() {
            return json_response(StatusCode::OK, render_json(frame, true).await);
        }
        (StatusCode::OK, Json(frame)).into_response()
    }
}

impl NativeFrame {
    /// Whether the frame carries a prompt's worth of top logprobs, whose
    /// rendering scales with the prompt.
    fn has_prompt_rows(&self) -> bool {
        self.logprob_keys
            .as_ref()
            .is_some_and(FrameKeys::has_prompt_rows)
            || self
                .frame
                .meta_info
                .as_ref()
                .is_some_and(|meta_info| !meta_info.input_top_logprobs.is_empty())
    }
}

impl GenerateItem {
    fn has_prompt_rows(&self) -> bool {
        matches!(self, Self::Frame(frame) if frame.has_prompt_rows())
    }
}

/// One unary `/generate` result: the frame, or the item's own error body (a
/// failed batch item is its own `{ "error": ... }` entry in the array).
#[derive(Debug, serde::Serialize)]
#[serde(untagged)]
pub(super) enum GenerateItem {
    // Boxed: a frame is ~300 bytes against the error's ~40, and a batch
    // array holds one per item.
    Frame(Box<NativeFrame>),
    Error(api::GenerateStreamError),
    /// An error body in a shape the schema does not cover (see [`error_item`]).
    ErrorJson(serde_json::Value),
}

/// Fold a unary request to its terminal HTTP result. Shared by single + batch.
pub(super) async fn drain_unary(
    call: &mut CoreCall,
    rid_str: &str,
    request: RequestState,
) -> (StatusCode, GenerateItem) {
    match drain_unary_frame(call, rid_str, request).await {
        Ok(frame) => (StatusCode::OK, GenerateItem::Frame(Box::new(frame))),
        Err(error) => (error.http_status(), error_item(&error)),
    }
}

/// [`drain_unary`]'s terminal frame, or the error that failed the call.
pub(super) async fn drain_unary_frame(
    call: &mut CoreCall,
    rid_str: &str,
    mut request: RequestState,
) -> Result<NativeFrame, CoreError> {
    let mut accumulated = CoreOutput::default();
    while let Some(item) = call.recv().await {
        match item {
            CoreEvent::Delta(mut out) => {
                request.observe(&mut out);
                accumulated.append_delta(&out);
            }
            CoreEvent::Finished(mut out) => {
                request.finish(&mut out);
                accumulated.append_delta(&out);
                let e2e_latency = Some(e2e_latency(&request.timing));
                return Ok(request.frame(
                    accumulated,
                    FrameMode::Unary,
                    rid_str,
                    None,
                    e2e_latency,
                ));
            }
            CoreEvent::Failed(error) => {
                request.fail(&error);
                return Err(error);
            }
        }
    }
    // Defensive fallback: CoreCall normally turns premature runtime
    // termination into a terminal Failed event before exposing stream end.
    Err(CoreError::ResponseTruncated)
}

/// Batch `/generate`: submit all sub-requests first (scheduler runs them together),
/// then either (unary) drain them concurrently into a request-ordered JSON array,
/// or (streaming) multiplex their streams into one SSE response, each frame carrying
/// its `index`.
/// Each submitted call owns its own cancellation. A failed unary item is its
/// own `{ "error": … }` entry; the batch response is 200. This differs from
/// Python on purpose: there, one item failing validation fails the whole batch
/// with a single 400.
async fn generate_batch(
    state: &AppState,
    requests: Vec<GenerateRequest>,
    stream: bool,
    mut request_states: Vec<RequestState>,
    received: ReceivedAs,
) -> Response {
    // No cross-item rid collision to worry about: `into_requests` rejected duplicate
    // rids within this batch, and `Rid::from_client` made each one unique against
    // every other in-flight request.
    let calls = match state.core.generate_batch(requests, received).await {
        Ok(calls) => calls.into_iter().zip(request_states).collect(),
        // The refusal refuses every item, before any was admitted: each
        // item's hook sees it.
        Err(error) => {
            for request in &mut request_states {
                request.fail(&error);
            }
            return native_core_error(error, stream);
        }
    };

    if stream {
        // Multiplex the N streams (mirrors the Python `_handle_batch_request` path);
        // Calls move into the stream so a disconnect aborts what's unfinished.
        use futures::StreamExt;
        let incremental = state.server_args.incremental_streaming_output;
        let s = generation_event_stream(calls, incremental, true)
            .map(|data| Ok::<_, Infallible>(Event::default().data(data)));
        sse_response(s)
    } else {
        // Unary: poll every item concurrently, as Python's gather does. `join_all`
        // preserves input order for the final JSON array, while each drain observes
        // its own terminal output promptly (important for per-item e2e_latency).
        let drained =
            futures::future::join_all(calls.into_iter().map(|(mut call, request)| async move {
                let client_rid = call.public_id().to_owned();
                let (_status, item) = drain_unary(&mut call, &client_rid, request).await;
                item
            }))
            .await;
        if drained.iter().any(GenerateItem::has_prompt_rows) {
            return json_response(StatusCode::OK, render_json(drained, true).await);
        }
        (StatusCode::OK, Json(drained)).into_response()
    }
}

/// Multiplex calls into SSE `data` strings + a final `[DONE]`; `with_index` tags
/// each frame (batch only), `incremental` = delta vs cumulative. Each call
/// aborts itself if the stream is dropped while it is unfinished.
pub(super) fn generation_event_stream(
    calls: Vec<(CoreCall, RequestState)>,
    incremental: bool,
    with_index: bool,
) -> impl futures::Stream<Item = String> {
    event_stream(calls, incremental, with_index, stream_error_json, true)
}

/// [`generation_event_stream`], writing a failed call's frame with
/// `error_frame`, and an abort's terminal frame as the frame.
pub(super) fn generation_event_stream_with(
    calls: Vec<(CoreCall, RequestState)>,
    incremental: bool,
    with_index: bool,
    error_frame: impl Fn(&CoreError, Option<u32>) -> String,
) -> impl futures::Stream<Item = String> {
    event_stream(calls, incremental, with_index, error_frame, false)
}

/// The streams' multiplexer; `abort_frames` ends an abort that carries an
/// `error_frame` on it (see [`abort_error_frame`]).
fn event_stream(
    calls: Vec<(CoreCall, RequestState)>,
    incremental: bool,
    with_index: bool,
    error_frame: impl Fn(&CoreError, Option<u32>) -> String,
    abort_frames: bool,
) -> impl futures::Stream<Item = String> {
    async_stream::stream! {
        use futures::StreamExt;

        let n = calls.len();
        let rid_strs: Vec<String> = calls
            .iter()
            .map(|(call, _)| call.public_id().to_owned())
            .collect();
        let mut requests: Vec<RequestState> = Vec::with_capacity(n);
        let mut accumulated: Vec<CoreOutput> = (0..n).map(|_| CoreOutput::default()).collect();

        // Batch position, tagged onto every frame (a single request omits it).
        let idx = |i: usize| with_index.then_some(i as u32);

        // Poll all receivers concurrently; re-arm a receiver's future after each
        // non-terminal frame so its stream keeps flowing.
        let mut futs = futures::stream::FuturesUnordered::new();
        for (i, (call, request)) in calls.into_iter().enumerate() {
            requests.push(request);
            futs.push(recv_indexed(i, call));
        }

        while let Some((i, call, items)) = futs.next().await {
            if items.is_empty() {
                // Defensive fallback: a premature runtime close is normally a
                // Failed event produced by CoreCall. Keep this item's call
                // armed if its semantic stream somehow ends unexpectedly.
                yield json_string(&CoreError::ResponseTruncated.stream_error(idx(i)));
                continue;
            }

            // Cumulative frames supersede one another, so a drained backlog collapses
            // to its last (Python's `out_list[-1]`); deltas can't be dropped.
            let mut coalesced = false; // a cumulative frame is pending
            let mut terminal = None;   // (finish_reason) of a `Done` in this batch
            let mut failed = None;     // an `Error` in this batch

            for item in items.into_iter().map(stream_event) {
                match item {
                    CoreEvent::Delta(mut out) => {
                        requests[i].observe(&mut out);
                        accumulated[i].append_delta(&out);
                        if incremental {
                            let out = delta_output(out, &accumulated[i]);
                            yield frame_json(requests[i].frame(out, FrameMode::Incremental, &rid_strs[i], idx(i), None)).await;
                        } else {
                            coalesced = true;
                        }
                    }
                    CoreEvent::Finished(mut out) => {
                        requests[i].finish(&mut out);
                        accumulated[i].append_delta(&out);
                        terminal = Some(out);
                    }
                    CoreEvent::Failed(error) => {
                        requests[i].fail(&error);
                        failed = Some(error);
                    }
                }
            }

            if let Some(error) = failed {
                yield error_frame(&error, idx(i));
            } else if let Some(out) = terminal {
                // The final frame carries the full cumulative state, so any
                // coalesced non-terminal frames are moot.
                let e2e_latency = Some(e2e_latency(&requests[i].timing));
                // The terminal frame is the accumulated output's last use, so
                // the cumulative form moves it out instead of cloning.
                let (out, mode) = if incremental {
                    (delta_output(out, &accumulated[i]), FrameMode::Incremental)
                } else {
                    (std::mem::take(&mut accumulated[i]), FrameMode::Cumulative)
                };
                let abort_frame = if abort_frames { abort_error_frame(&out, idx(i)) } else { None };
                // Built either way: the hook sees the request finish.
                let frame = requests[i].frame(out, mode, &rid_strs[i], idx(i), e2e_latency);
                match abort_frame {
                    Some(abort_frame) => yield abort_frame,
                    None => yield frame_json(frame).await,
                }
            } else {
                if coalesced {
                    // An intermediate cumulative frame has to clone: the accumulated
                    // output stays behind for the next one.
                    let out = accumulated[i].clone();
                    yield frame_json(requests[i].frame(out, FrameMode::Cumulative, &rid_strs[i], idx(i), None)).await;
                }
                futs.push(recv_indexed(i, call)); // keep this item flowing
            }
        }
        yield "[DONE]".to_string();
    }
}

/// A stream's view of `event`: a scheduler abort that carried an error status
/// ends a native stream as Python's server ends it, on a normal terminal frame
/// whose `meta_info.finish_reason` is the abort, status code and message
/// included. A unary response reports the abort's status instead.
fn stream_event(event: CoreEvent) -> CoreEvent {
    match event {
        CoreEvent::Failed(error) => match error.into_rejected_output() {
            Ok(output) => CoreEvent::Finished(output),
            Err(error) => CoreEvent::Failed(error),
        },
        event => event,
    }
}

/// Python's `e2e_latency` is `finished_time - created_time`, in seconds, and is
/// attached only when the request finishes. The Rust native API owns the same
/// lifecycle boundary, so it sets the value while handling the terminal egress
/// item rather than putting API-only timing onto every shared core output.
fn e2e_latency(timing: &RequestTiming) -> f64 {
    let (time_to_first_token, e2e_latency) = timing
        .terminal_latencies()
        .expect("a successful terminal output has complete request timing");
    debug_assert!(time_to_first_token <= e2e_latency);
    e2e_latency.as_secs_f64()
}

/// One incremental streaming frame's output: this step's delta with the
/// cumulative counts in `meta_info` (see [`CoreOutput::with_cumulative_counts`]).
fn delta_output(delta: CoreOutput, accumulated: &CoreOutput) -> CoreOutput {
    delta.with_cumulative_counts(accumulated)
}

/// The SSE `data` text of one `api.v1` item (a frame or an error).
fn json_string<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_string(value).expect("api.v1 types serialize to JSON")
}

/// [`json_string`], on the blocking pool when `off_worker`: a prompt's top
/// logprobs take long enough to render to stall an async worker.
async fn render_json<T: serde::Serialize + Send + 'static>(value: T, off_worker: bool) -> String {
    if !off_worker {
        return json_string(&value);
    }
    match tokio::task::spawn_blocking(move || json_string(&value)).await {
        Ok(json) => json,
        Err(error) => std::panic::resume_unwind(error.into_panic()),
    }
}

/// A stream frame's `data` text (see [`NativeFrame::has_prompt_rows`]).
async fn frame_json(frame: NativeFrame) -> String {
    let off_worker = frame.has_prompt_rows();
    render_json(frame, off_worker).await
}

/// A unary response of rendered JSON, as `Json` answers.
fn json_response(status: StatusCode, json: String) -> Response {
    (
        status,
        [(
            http::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        )],
        json,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::buffers::{BufferData, BufferStore};
    use crate::message::request::{REFUSED_BODY_FIELDS, RequestKind};
    use crate::message::response::{ChunkEvent, ResponseItem};
    use crate::tokenizer_manager::wiring::TmEvent;
    use crate::utils::error::Error;
    use axum::body::Body;
    use axum::http::Request;
    use futures::StreamExt;
    use std::time::Duration;
    use tokio::sync::mpsc;
    use tower::ServiceExt;

    fn frame(rid: u64, text: &str) -> ResponseItem {
        ResponseItem::Frame(ChunkEvent {
            rid: Rid::from(rid.to_string()),
            text: text.into(),
            completion_tokens: 1,
            ..Default::default()
        })
    }
    fn done(rid: u64, text: &str) -> ResponseItem {
        ResponseItem::Done(ChunkEvent {
            rid: Rid::from(rid.to_string()),
            text: text.into(),
            completion_tokens: 1,
            // Parsed from the wire map Python emits, not a hand-built enum.
            finish_reason: Some(
                serde_json::from_value(serde_json::json!({"type": "length", "length": 1}))
                    .expect("finish reason must parse"),
            ),
            ..Default::default()
        })
    }
    fn parse(s: &str) -> serde_json::Value {
        serde_json::from_str(s).expect("frame is JSON")
    }

    fn timed_call(rid: u64, rx: mpsc::Receiver<ResponseItem>) -> (CoreCall, RequestState) {
        timed_call_with_abort(rid, rx, flume::unbounded().0)
    }

    fn timed_call_with_abort(
        rid: u64,
        rx: mpsc::Receiver<ResponseItem>,
        abort_tx: flume::Sender<crate::tokenizer_manager::wiring::AbortSource>,
    ) -> (CoreCall, RequestState) {
        (
            CoreCall::from_test_generation_parts(Rid::from(rid.to_string()), rx, abort_tx),
            RequestState {
                timing: RequestTiming {
                    created_at: Instant::now() - Duration::from_millis(10),
                    time_to_first_token: None,
                    e2e_latency: None,
                },
                scheduler_decode_latency: None,
                report_decode_throughput: false,
                output_token_logprobs: 0,
                customized_info: CustomizedInfoState::default(),
                hook: None,
                top_logprobs: None,
            },
        )
    }

    #[tokio::test]
    async fn health_is_unavailable_before_startup_warmup_finishes() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let state = Arc::new(AppState {
            core: crate::api_server::handlers::CoreHandle::new(
                intake_tx,
                abort_tx,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: false,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::default(),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });

        let response = health_generate(State(state), Duration::ZERO, true).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(intake_rx.try_recv().is_err());
        assert!(abort_rx.try_recv().is_err());
    }

    /// The generation-free `/health` of a multimodal model answers 503 until
    /// its MM processor is installed, even with startup warmup skipped, since
    /// a generation sent earlier would wait in admission; and again once a
    /// runtime thread has died of a panic.
    #[tokio::test]
    async fn generation_free_health_waits_for_the_mm_processor_and_fails_on_a_panic() {
        struct NoMedia;
        impl crate::multi_modality::worker::MmProcessor for NoMedia {
            fn process(
                &self,
                _input_ids: crate::message::types::TokenIds,
                _mm: crate::message::request::MmData,
            ) -> Result<
                crate::multi_modality::worker::MmProcessOutput,
                crate::multi_modality::worker::MediaError,
            > {
                unreachable!("no request carries media")
            }
        }
        let thread_panics = Arc::new(crate::utils::threads::ThreadPanics::default());
        let state = Arc::new(AppState {
            core: crate::api_server::handlers::CoreHandle::new(
                flume::unbounded().0,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: thread_panics.clone(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: true,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::default(),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });

        let response = health_without_generation(State(state.clone())).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(state.core.set_mm_processor(Arc::new(NoMedia)));
        let response = health_without_generation(State(state.clone())).await;
        assert_eq!(response.status(), StatusCode::OK);
        thread_panics.record_thread_death("test-pool", &"injected panic");
        let response = health_without_generation(State(state)).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// `/health` answers 503 while Python runs `--warmups` through the
    /// listener, though startup warmup already finished, so the router sends
    /// no traffic before the warmups compiled what they exist to compile.
    #[tokio::test]
    async fn health_waits_for_custom_warmups() {
        let state = Arc::new(AppState {
            core: crate::api_server::handlers::CoreHandle::new(
                flume::unbounded().0,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::default(),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                    thread_panics: Default::default(),
                },
            ),
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        state.core.hold_for_custom_warmups();

        let response = health_without_generation(State(state.clone())).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        state.core.finish_custom_warmups();
        let response = health_without_generation(State(state)).await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// A healthy `/health_generate` carries the configured metadata headers;
    /// `/health` sharing the probe does not.
    #[tokio::test]
    async fn healthy_probe_carries_configured_headers() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, _abort_rx) = flume::unbounded();
        let activity: crate::tokenizer_manager::from_scheduler::ActivityCounter =
            Default::default();
        let server_args = crate::message::config::ServerArgs {
            health_generate_headers: [
                ("x-custom-header".to_string(), "v".to_string()),
                ("x-rust-server".to_string(), "health".to_string()),
            ]
            .into(),
            ..Default::default()
        };
        let state = Arc::new(AppState {
            core: crate::api_server::handlers::CoreHandle::new(
                intake_tx,
                abort_tx,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: activity.clone(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::default(),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            generation_policy: crate::message::request::GenerationPolicy::from(&server_args),
            server_args: Arc::new(server_args),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        // Each probe that reaches intake counts as scheduler output.
        tokio::spawn(async move {
            while intake_rx.recv_async().await.is_ok() {
                activity.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        });

        let response = health_generate(State(state.clone()), Duration::from_secs(5), true).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-custom-header"], "v");
        assert_eq!(response.headers()["x-rust-server"], "health");

        let response = health_generate(State(state), Duration::from_secs(5), false).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().get("x-custom-header").is_none());
    }

    /// The PD decode heartbeat on `/health` never waits on the scheduler:
    /// a busy prefill must not miss it and get dropped by decode.
    #[tokio::test]
    async fn bootstrap_heartbeat_health_sends_no_probe() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let state = Arc::new(AppState {
            core: crate::api_server::handlers::CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: true,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::default(),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        let request = Request::get("/health")
            .header(BOOTSTRAP_HEARTBEAT_HEADER, "1")
            .body(Body::empty())
            .unwrap();
        let response = tokio::time::timeout(
            Duration::from_secs(1),
            health_routes().with_state(state).oneshot(request),
        )
        .await
        .expect("the heartbeat must not wait on the scheduler")
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(intake_rx.try_recv().is_err());
    }

    /// A layer's [`crate::GenerateExt`]: the msgpack map `{"k": true}`.
    const TEST_EXT: &[u8] = b"\x81\xa1k\xc3";

    /// Also: an HTTP layer's [`crate::RequestStart`] starts the request's
    /// timing, so `e2e_latency` covers the layer's work too; with `ext`, its
    /// [`crate::GenerateExt`] reaches the request and leaves as the `ext`
    /// buffer, which a request without one does not carry.
    async fn assert_native_http_rid_echo(client_rid: &str, stream: bool, ext: bool) {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let core = crate::api_server::handlers::CoreHandle::new(
            intake_tx,
            abort_tx,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let state = Arc::new(AppState {
            core,
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });

        let (finish_tx, finish_rx) = tokio::sync::oneshot::channel();
        let responder = tokio::spawn(async move {
            let TmEvent::Intake {
                mut request,
                admission,
            } = intake_rx.recv_async().await.unwrap()
            else {
                panic!("HTTP generation must enter through core intake");
            };
            assert!(admission.try_accept());
            let RequestKind::Generate(generate) = &mut request.kind else {
                panic!("/generate must submit a generation request");
            };
            assert_eq!(generate.input_ids.as_deref(), Some([1, 2].as_slice()));
            let buffers = generate.take_buffers();
            let ext_bytes = match crate::message::buffers::find(&buffers, "ext").map(|b| &b.store) {
                Some(BufferStore::Inline(BufferData::U8(bytes))) => Some(bytes.clone()),
                None => None,
                Some(store) => panic!("ext must be inline bytes: {store:?}"),
            };
            assert_eq!(ext_bytes.as_deref(), ext.then_some(TEST_EXT));
            let rid = request.rid.clone();
            if stream {
                request
                    .sink
                    .try_send(ResponseItem::Frame(ChunkEvent {
                        rid: rid.clone(),
                        text: "o".into(),
                        prompt_tokens: 2,
                        completion_tokens: 1,
                        ..Default::default()
                    }))
                    .unwrap();
                finish_rx.await.unwrap();
            }
            request
                .sink
                .try_send(ResponseItem::Done(ChunkEvent {
                    rid,
                    text: if stream { "k" } else { "ok" }.into(),
                    prompt_tokens: 2,
                    completion_tokens: if stream { 1 } else { 2 },
                    finish_reason: serde_json::from_value(serde_json::json!({
                        "type": "length",
                        "length": 2
                    }))
                    .unwrap(),
                    ..Default::default()
                }))
                .unwrap();
        });

        let layer_work = Duration::from_secs(5);
        let mut request = Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .extension(crate::RequestStart(
                Instant::now().checked_sub(layer_work).unwrap(),
            ));
        if ext {
            request = request.extension(crate::GenerateExt(TEST_EXT.to_vec()));
        }
        let request = request
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "rid": client_rid,
                    "input_ids": [1, 2],
                    "sampling_params": {"max_new_tokens": 2},
                    "stream": stream,
                }))
                .unwrap(),
            ))
            .unwrap();
        let response = routes().with_state(state).oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body_stream = response.into_body().into_data_stream();
        let mut body = Vec::new();
        if stream {
            // Read the first SSE frame before Done, avoiding cumulative coalescing.
            body.extend_from_slice(&body_stream.next().await.unwrap().unwrap());
            finish_tx.send(()).unwrap();
        }
        while let Some(chunk) = body_stream.next().await {
            body.extend_from_slice(&chunk.unwrap());
        }
        responder.await.unwrap();
        let values: Vec<serde_json::Value> = if stream {
            String::from_utf8(body.to_vec())
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str(data).unwrap())
                .collect()
        } else {
            vec![serde_json::from_slice(&body).unwrap()]
        };
        assert!(!values.is_empty());
        if stream {
            assert!(
                values.len() >= 2,
                "stream must carry intermediate and terminal frames"
            );
        }
        for value in &values {
            assert_eq!(value["meta_info"]["id"], client_rid);
        }
        let value = values.last().unwrap();
        assert_eq!(value["text"], "ok");
        assert_eq!(value["meta_info"]["id"], client_rid);
        assert_eq!(value["meta_info"]["prompt_tokens"], 2);
        assert_eq!(value["meta_info"]["completion_tokens"], 2);
        let e2e_latency = value["meta_info"]["e2e_latency"].as_f64().unwrap();
        assert!(e2e_latency >= layer_work.as_secs_f64(), "{e2e_latency}");
        assert!(abort_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn unary_http_generate_round_trips_through_frontend_handle() {
        assert_native_http_rid_echo("client-rid", false, true).await;
    }

    #[tokio::test]
    async fn long_rids_round_trip_through_unary_and_streaming_http() {
        for client_rid in ["x".repeat(200), "é".repeat(128)] {
            for stream in [false, true] {
                assert_native_http_rid_echo(&client_rid, stream, false).await;
            }
        }
    }

    /// A unary P/D prefill request the scheduler admitted is aborted when its
    /// client's connection closes before any response byte: the server drops
    /// the handler, and the generation's guard tells the scheduler. A router
    /// whose prefill connection is lost before headers needs no abort of its own.
    #[tokio::test]
    async fn closed_connection_aborts_admitted_unary_prefill() {
        use crate::tokenizer_manager::wiring::AbortSource;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let core = crate::api_server::handlers::CoreHandle::new(
            intake_tx,
            abort_tx,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                startup_ready: true,
                is_disaggregation: true,
                mm_limits: Default::default(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
                thread_panics: Default::default(),
            },
        );
        let state = Arc::new(AppState {
            core,
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        // Served like the API listener: axum over hyper's default HTTP/1 settings.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                routes()
                    .with_state(state)
                    .into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await
            .unwrap()
        });

        let body = serde_json::to_vec(&serde_json::json!({
            "rid": "prefill-rid",
            "input_ids": [1, 2],
            "sampling_params": {"max_new_tokens": 1},
            "bootstrap_host": "127.0.0.1",
            "bootstrap_port": 8998,
            "bootstrap_room": 7,
        }))
        .unwrap();
        let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!(
            "POST /generate HTTP/1.1\r\nhost: {addr}\r\ncontent-type: application/json\r\n\
             content-length: {}\r\n\r\n",
            body.len()
        );
        socket.write_all(head.as_bytes()).await.unwrap();
        socket.write_all(&body).await.unwrap();

        let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap() else {
            panic!("HTTP generation must enter through core intake");
        };
        assert!(admission.try_accept());
        let mut byte = [0u8; 1];
        assert!(
            tokio::time::timeout(Duration::from_millis(200), socket.read(&mut byte))
                .await
                .is_err(),
            "no response byte while the request is admitted"
        );
        drop(socket);

        let aborted = tokio::time::timeout(Duration::from_secs(5), abort_rx.recv_async())
            .await
            .expect("the closed connection must abort the admitted request")
            .unwrap();
        assert!(
            matches!(&aborted, AbortSource::Guard(rid) if *rid == request.rid),
            "{aborted:?}"
        );
        assert!(abort_rx.try_recv().is_err());
    }

    /// Each item `body` submits under `server_args`: its `max_new_tokens`, and
    /// whether that value is marked defaulted.
    async fn submitted_max_new_tokens(
        server_args: crate::message::config::ServerArgs,
        body: impl ToString,
        items: usize,
    ) -> Vec<(Option<i64>, bool)> {
        let (intake_tx, intake_rx) = flume::unbounded();
        let core = crate::api_server::handlers::CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let state = Arc::new(AppState {
            core,
            generation_policy: GenerationPolicy::from(&server_args),
            server_args: Arc::new(server_args),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        let responder = tokio::spawn(async move {
            let mut submitted = Vec::new();
            for _ in 0..items {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("expected an intake");
                };
                assert!(admission.try_accept());
                let RequestKind::Generate(generate) = &request.kind else {
                    panic!("/generate must submit a generation request");
                };
                submitted.push((
                    generate.sampling_params.max_new_tokens,
                    generate.max_new_tokens_defaulted,
                ));
                request.sink.try_send(done(0, "ok")).unwrap();
            }
            submitted
        });
        let request = Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        // As the app serves it, with no body limit.
        let response = routes()
            .layer(axum::extract::DefaultBodyLimit::disable())
            .with_state(state)
            .oneshot(request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        responder.await.unwrap()
    }

    /// Each sample of a batch prompt keeps its prompt's `max_new_tokens`, and
    /// whether the client sent it.
    #[tokio::test]
    async fn parallel_samples_keep_their_prompts_limit() {
        let args = crate::message::config::ServerArgs::default();
        let body = serde_json::json!({
            "text": ["a", "b"],
            "sampling_params": [{"n": 2, "max_new_tokens": 7}, {"n": 2}],
        });
        let default = Some(args.default_max_new_tokens);
        let submitted = submitted_max_new_tokens(args, body, 4).await;
        let default = default.map(|limit| serde_json::from_value(limit.into()).unwrap());
        assert_eq!(
            submitted,
            [
                (Some(7), false),
                (Some(7), false),
                (default, true),
                (default, true)
            ]
        );
    }

    /// `POST /generate` with `n = 2` for two prompts against a stand-in
    /// scheduler, which takes all four samples and then answers them in reverse:
    /// `(response, abort channel)`, the samples numbered in submission order.
    /// With `finish` false it sends each a first frame and leaves them running.
    async fn parallel_generate(
        stream: bool,
        finish: bool,
    ) -> (
        Response,
        flume::Receiver<crate::tokenizer_manager::wiring::AbortSource>,
        tokio::task::JoinHandle<Vec<crate::message::request::Request>>,
    ) {
        let (intake_tx, intake_rx) = flume::unbounded();
        let (abort_tx, abort_rx) = flume::unbounded();
        let core = crate::api_server::handlers::CoreHandle::new(
            intake_tx,
            abort_tx,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                peer_endpoints: Vec::new(),
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let state = Arc::new(AppState {
            core,
            server_args: Arc::new(Default::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        let scheduler = tokio::spawn(async move {
            let mut running = Vec::new();
            for _ in 0..4 {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("expected an intake");
                };
                assert!(admission.try_accept());
                running.push(request);
            }
            for (sample, request) in running.iter().enumerate().rev() {
                let RequestKind::Generate(generate) = &request.kind else {
                    panic!("/generate must submit a generation request");
                };
                assert_eq!(generate.sampling_params.n, 1);
                let chunk = ChunkEvent {
                    rid: request.rid.clone(),
                    text: format!("{:?}#{sample}", generate.input_ids.as_ref().unwrap()),
                    completion_tokens: 1,
                    ..Default::default()
                };
                let item = if finish {
                    ResponseItem::Done(ChunkEvent {
                        finish_reason: serde_json::from_value(
                            serde_json::json!({"type": "length", "length": 1}),
                        )
                        .unwrap(),
                        ..chunk
                    })
                } else {
                    ResponseItem::Frame(chunk)
                };
                request.sink.try_send(item).unwrap();
            }
            running
        });
        let body = serde_json::json!({
            "input_ids": [[1], [2]],
            "rid": "r",
            "sampling_params": {"n": 2, "max_new_tokens": 1},
            "stream": stream,
        });
        let request = Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = routes().with_state(state).oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        (response, abort_rx, scheduler)
    }

    /// Every sample answers in its own place whatever order they finish in: the
    /// JSON array lists a prompt's samples together, and a stream's `index`
    /// names the same position.
    #[tokio::test]
    async fn parallel_samples_answer_in_prompt_order() {
        let want = [
            ("r_0", "[1]#0"),
            ("r_1", "[1]#1"),
            ("r_2", "[2]#2"),
            ("r_3", "[2]#3"),
        ];
        for stream in [false, true] {
            let (response, aborts, _scheduler) = parallel_generate(stream, true).await;
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let mut items: Vec<serde_json::Value> = if stream {
                let body = std::str::from_utf8(&body).unwrap();
                assert_eq!(body.matches("[DONE]").count(), 1);
                body.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(|data| serde_json::from_str(data).unwrap())
                    .collect()
            } else {
                serde_json::from_slice(&body).unwrap()
            };
            if stream {
                items.sort_by_key(|item| item["index"].as_u64().unwrap());
            }
            assert_eq!(items.len(), want.len());
            for (index, (item, (rid, text))) in items.iter().zip(want).enumerate() {
                assert_eq!(item["meta_info"]["id"], rid);
                assert_eq!(item["text"], text);
                if stream {
                    assert_eq!(item["index"], index);
                }
            }
            assert!(aborts.try_recv().is_err(), "every sample finished");
        }
    }

    /// A client that leaves mid-stream has every one of its samples aborted.
    #[tokio::test]
    async fn dropped_parallel_stream_aborts_every_sample() {
        use futures::StreamExt;
        let (response, aborts, scheduler) = parallel_generate(true, false).await;
        let mut body = response.into_body().into_data_stream();
        body.next().await.unwrap().unwrap();
        let running = scheduler.await.unwrap();
        assert!(aborts.try_recv().is_err());
        drop(body);
        assert_eq!(aborts.drain().count(), running.len());
    }

    /// A body `/generate` refuses before the core sees it is answered with the
    /// bare message, as Python's `ValueError` text, in the shape the client
    /// asked for (a 400, or one in-stream error frame), and logged with the
    /// reason, as Python's `[http_server] Error:` line is.
    #[tokio::test]
    async fn refused_bodies_answer_and_log_the_bare_reason() {
        let core = crate::api_server::handlers::CoreHandle::new(
            flume::unbounded().0,
            flume::unbounded().0,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                peer_endpoints: Vec::new(),
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let server_args = crate::message::config::ServerArgs::default();
        let state = Arc::new(AppState {
            core,
            generation_policy: GenerationPolicy::from(&server_args),
            server_args: Arc::new(server_args),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        let app = routes().with_state(state.clone());
        // Each field Python acts on outside the schema, set.
        let refused_fields = REFUSED_BODY_FIELDS.map(|field| {
            (
                serde_json::json!({"text": "hi", field: true}),
                format!("{field} is not supported by the Rust server"),
            )
        });
        for (body, message) in [
            (
                serde_json::json!({"text": "hi", "input_ids": [1]}),
                "provide either `text` or `input_ids`, not both",
            ),
            (
                serde_json::json!({"text": "hi", "custom_logit_processor": "cls"}),
                "custom_logit_processor is not supported by the Rust server",
            ),
            (
                serde_json::json!({"text": "hi", "sampling_logprobs_mode": "support"}),
                "sampling_logprobs_mode can only be set when return_sampling_mask=true.",
            ),
            (
                serde_json::json!({"text": "hi", "sampling_logprobs_mode": [null]}),
                "sampling_logprobs_mode can only be set when return_sampling_mask=true.",
            ),
            (
                serde_json::json!({"text": ["a", "b"], "sampling_logprobs_mode": [null, "support"]}),
                "sampling_logprobs_mode can only be set when return_sampling_mask=true.",
            ),
            (
                serde_json::json!({
                    "text": "hi",
                    "return_sampling_mask": true,
                    "sampling_logprobs_mode": "support",
                }),
                "return_sampling_mask is not supported by the Rust server",
            ),
            (
                serde_json::json!({"text": ["a", "b"], "token_indices_to_pool": [null, [0]]}),
                "token_indices_to_pool is not supported by the Rust server",
            ),
            (
                serde_json::json!({"text": "hi", "watermark": {"enabled": true}}),
                "watermark is not supported by the Rust server",
            ),
        ]
        .map(|(body, message)| (body, message.to_owned()))
        .into_iter()
        .chain(refused_fields)
        {
            for stream in [false, true] {
                let mut body = body.clone();
                body["stream"] = stream.into();
                let logs = crate::utils::logging::capture_logs();
                let request = Request::builder()
                    .method("POST")
                    .uri("/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap();
                let response = app.clone().oneshot(request).await.unwrap();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
                    .await
                    .unwrap();
                let text = std::str::from_utf8(&bytes).unwrap();
                let error = if stream {
                    assert_eq!(status, StatusCode::OK, "{body}");
                    let frame = text
                        .strip_prefix("data: ")
                        .and_then(|rest| rest.strip_suffix("\n\ndata: [DONE]\n\n"))
                        .unwrap_or_else(|| panic!("one error frame then [DONE]: {text}"));
                    parse(frame)
                } else {
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
                    parse(text)
                };
                assert_eq!(error["error"]["message"], message, "{body}");
                assert_eq!(error["error"]["code"], 400, "{body}");
                // Python's stream frame names the error's type and that a
                // retry won't help; its unary body has neither.
                if stream {
                    assert_eq!(error["error"]["type"], "invalid_request_error", "{body}");
                    assert_eq!(error["error"]["retryable"], false, "{body}");
                } else {
                    assert!(error["error"].get("type").is_none(), "{body}");
                    assert!(error["error"].get("retryable").is_none(), "{body}");
                }
                let rejections = logs.rejections();
                assert!(
                    matches!(rejections.as_slice(), [line] if line.contains("WARN") && line.contains(&message)),
                    "{rejections:?}"
                );
            }
        }
        // A layer's GenerateExt is for one request: on a batch it is the
        // server's error, logged as one.
        let logs = crate::utils::logging::capture_logs();
        let request = Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .extension(crate::GenerateExt(TEST_EXT.to_vec()))
            .body(Body::from(r#"{"text": ["a", "b"]}"#))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let message = "a batch /generate body cannot carry a GenerateExt";
        assert_eq!(
            parse(std::str::from_utf8(&bytes).unwrap())["error"]["message"],
            message
        );
        let rejections = logs.rejections();
        assert!(
            matches!(rejections.as_slice(), [line] if line.contains("ERROR") && line.contains(message)),
            "{rejections:?}"
        );
        // A mode or field Python reads as unset passes, as do the fields
        // Python acts on only under a flag Rust-server mode refuses at startup,
        // and `mm_content_hashes`, which only verify the media.
        let unset_fields = REFUSED_BODY_FIELDS.iter().flat_map(|field| {
            [
                serde_json::json!(null),
                serde_json::json!(false),
                serde_json::json!(""),
                serde_json::json!({"enabled": false}),
                serde_json::json!([null, false, {"enabled": false}]),
            ]
            .map(|value| serde_json::json!({"text": "hi", *field: value}))
        });
        for body in [
            serde_json::json!({"text": "hi", "sampling_logprobs_mode": null}),
            serde_json::json!({"text": ["a", "b"], "sampling_logprobs_mode": [null, null, "support"]}),
            serde_json::json!({
                "text": "hi",
                "lora_id": "x",
                "return_routed_experts": true,
                "routed_experts_start_len": 1,
                "return_indexer_topk": true,
                "multi_item_delimiter_indices": [1],
                "mm_content_hashes": [["sha256:0"]],
            }),
        ]
        .into_iter()
        .chain(unset_fields)
        {
            assert!(generate_requests(&state, body.clone()).is_ok(), "{body}");
        }
        // A body the schema refuses is refused as such first, unlogged, as
        // Python's contract check is.
        let logs = crate::utils::logging::capture_logs();
        let body = serde_json::json!({
            "text": "hi",
            "stream": true,
            "sampling_params": {"unknown": 1},
            "sampling_logprobs_mode": "support",
        });
        let (status, message, _) = generate_requests(&state, body).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(message.contains("unknown"), "{message}");
        assert!(logs.rejections().is_empty());
    }

    /// `/generate` checks the DP rank a body names as Python does: a rank
    /// outside the deployment is a 400 with Python's message, logged once.
    #[tokio::test]
    async fn generate_refuses_a_routed_dp_rank_out_of_range() {
        let state = Arc::new(AppState {
            core: crate::api_server::handlers::CoreHandle::new(
                flume::unbounded().0,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::default(),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            generation_policy: GenerationPolicy::default(),
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        let (body, rank) = (r#"{"input_ids": [1], "routed_dp_rank": 3}"#, 3);
        let logs = crate::utils::logging::capture_logs();
        let request = Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let response = routes()
            .with_state(state.clone())
            .oneshot(request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        let reply = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let message = format!("routed_dp_rank={rank} out of range [0, 1)");
        assert_eq!(
            parse(std::str::from_utf8(&reply).unwrap())["error"]["message"],
            message
        );
        let rejections = logs.rejections();
        assert!(
            matches!(rejections.as_slice(), [line] if line.contains("WARN") && line.contains(&message)),
            "{rejections:?}"
        );
    }

    /// An item whose `sampling_params` name no `max_new_tokens` is marked
    /// defaulted and keeps the value the fills gave it (the preferred one, else
    /// the launch default); one that names it, even as null, keeps the client's. A
    /// list is marked object by object, and one object marks every item.
    #[tokio::test]
    async fn generate_marks_each_max_new_tokens_the_client_omits() {
        use crate::message::config::{PreferredSamplingParams, ServerArgs};
        let args = |preferred: Option<serde_json::Value>| ServerArgs {
            preferred_sampling_params: preferred.map(PreferredSamplingParams),
            ..Default::default()
        };
        let preferred = Some(serde_json::json!({"temperature": 1.0, "max_new_tokens": 4096}));
        let cases = [
            (
                args(preferred.clone()),
                serde_json::json!({"input_ids": [1]}),
                vec![(Some(4096), true)],
            ),
            (
                args(preferred.clone()),
                serde_json::json!({"input_ids": [1], "sampling_params": {"top_p": 0.5}}),
                vec![(Some(4096), true)],
            ),
            (
                args(None),
                serde_json::json!({"input_ids": [1]}),
                vec![(Some(128), true)],
            ),
            (
                args(preferred.clone()),
                serde_json::json!({"input_ids": [1], "sampling_params": {"max_new_tokens": 8}}),
                vec![(Some(8), false)],
            ),
            (
                args(preferred.clone()),
                serde_json::json!({"input_ids": [1], "sampling_params": {"max_new_tokens": null}}),
                vec![(None, false)],
            ),
            (
                args(preferred.clone()),
                serde_json::json!({
                    "input_ids": [[1], [2]],
                    "sampling_params": [{}, {"max_new_tokens": 8}],
                }),
                vec![(Some(4096), true), (Some(8), false)],
            ),
            (
                args(preferred),
                serde_json::json!({
                    "input_ids": [[1], [2]],
                    "sampling_params": {"max_new_tokens": 8},
                }),
                vec![(Some(8), false), (Some(8), false)],
            ),
        ];
        for (server_args, body, expected) in cases {
            let submitted =
                submitted_max_new_tokens(server_args, body.clone(), expected.len()).await;
            assert_eq!(submitted, expected, "{body}");
        }
    }

    /// A million `input_ids` are parsed and decoded on the blocking pool, so
    /// the async worker runs its other tasks on time meanwhile.
    #[tokio::test]
    async fn a_large_body_does_not_stall_the_worker() {
        let ids = vec!["7"; 1 << 20].join(",");
        let body = format!(r#"{{"input_ids": [{ids}]}}"#);
        let done = Arc::new(AtomicBool::new(false));
        let ticker = tokio::spawn({
            let done = done.clone();
            async move {
                let mut worst = Duration::ZERO;
                while !done.load(Ordering::Relaxed) {
                    let start = Instant::now();
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    worst = worst.max(start.elapsed());
                }
                worst
            }
        });
        tokio::task::yield_now().await;
        let submitted = submitted_max_new_tokens(Default::default(), body, 1).await;
        done.store(true, Ordering::Relaxed);
        let worst = ticker.await.unwrap();
        assert_eq!(submitted, vec![(Some(128), true)]);
        assert!(
            worst < Duration::from_millis(200),
            "the ticker stalled {worst:?}"
        );
    }

    /// `use_remaining_context` reads as an explicit null past the preferred value,
    /// object by object; a limit the client sent still wins.
    #[tokio::test]
    async fn use_remaining_context_reads_as_an_explicit_null() {
        use crate::message::config::{PreferredSamplingParams, ServerArgs};
        let server_args = ServerArgs {
            preferred_sampling_params: Some(PreferredSamplingParams(
                serde_json::json!({"max_new_tokens": 4096}),
            )),
            ..Default::default()
        };
        let body = serde_json::json!({
            "input_ids": [[1], [2], [3]],
            "sampling_params": [
                {"use_remaining_context": true},
                {"use_remaining_context": true, "max_new_tokens": 8},
                {"use_remaining_context": false},
            ],
        });
        let submitted = submitted_max_new_tokens(server_args, body, 3).await;
        assert_eq!(
            submitted,
            vec![(None, true), (Some(8), false), (Some(4096), true)]
        );
    }

    /// An omitted `max_new_tokens` takes the launch default, beneath the
    /// request's own value and the preferred sampling params; a `None`
    /// default is no limit. Whichever fill supplies it, it is marked defaulted.
    #[tokio::test]
    async fn omitted_max_new_tokens_takes_the_launch_default() {
        use crate::message::config::{PreferredSamplingParams, ServerArgs};
        let args = |default_max_new_tokens, preferred: Option<serde_json::Value>| ServerArgs {
            default_max_new_tokens,
            preferred_sampling_params: preferred.map(PreferredSamplingParams),
            ..Default::default()
        };
        let omitted = serde_json::json!({"input_ids": [1, 2]});
        let explicit = serde_json::json!({
            "input_ids": [1, 2],
            "sampling_params": {"max_new_tokens": 3},
        });
        let preferred = Some(serde_json::json!({"max_new_tokens": 7}));
        for (server_args, body, expected) in [
            (args(Some(4096), None), &omitted, (Some(4096), true)),
            (args(None, None), &omitted, (None, true)),
            (args(Some(4096), preferred), &omitted, (Some(7), true)),
            (args(Some(4096), None), &explicit, (Some(3), false)),
        ] {
            assert_eq!(
                submitted_max_new_tokens(server_args, body.clone(), 1).await,
                vec![expected],
                "{body}"
            );
        }
    }

    #[test]
    fn request_timing_records_ttft_once_and_e2e_on_finish() {
        let mut timing = RequestTiming {
            created_at: Instant::now() - Duration::from_millis(10),
            time_to_first_token: None,
            e2e_latency: None,
        };
        assert!(timing.terminal_latencies().is_none());

        timing.observe_first_output();
        let time_to_first_token = timing.time_to_first_token.unwrap();
        timing.observe_first_output();
        assert_eq!(
            timing.time_to_first_token,
            Some(time_to_first_token),
            "later output must not overwrite TTFT"
        );

        assert!(timing.decode_latency().is_none(), "unfinished");
        timing.finish();
        let (recorded_ttft, e2e_latency) = timing.terminal_latencies().unwrap();
        assert_eq!(recorded_ttft, time_to_first_token);
        assert!(e2e_latency >= recorded_ttft);
        assert_eq!(timing.decode_latency(), Some(e2e_latency - recorded_ttft));

        timing.finish();
        assert_eq!(
            timing.terminal_latencies(),
            Some((recorded_ttft, e2e_latency)),
            "later terminal handling must not overwrite E2E latency"
        );

        let mut first_is_terminal = RequestTiming::new();
        first_is_terminal.observe_terminal_output();
        assert_eq!(
            first_is_terminal.decode_latency(),
            Some(Duration::ZERO),
            "a request that finishes in its first output has no decode interval"
        );
    }

    /// A model package's hook: the request's `top_p` on every frame, a
    /// top-level key on its first frame, and the decode latency on its last.
    /// It logs what it saw of each request's start and end.
    #[derive(Clone, Debug, Default)]
    struct TopPHook {
        log: Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    }

    struct TopPFrames {
        top_p: f64,
        first: bool,
        /// What the hook saw at the start: the rid, a header, the submitted
        /// `top_k` and the client's own sampling params.
        started: serde_json::Value,
        log: Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    }

    impl TopPFrames {
        fn logging(log: &Arc<std::sync::Mutex<Vec<serde_json::Value>>>) -> Box<Self> {
            Box::new(Self {
                top_p: 0.0,
                first: true,
                started: serde_json::Value::Null,
                log: log.clone(),
            })
        }
    }

    impl crate::GenerateHook for TopPHook {
        fn start(
            &self,
            request: &GenerateRequest,
            headers: &HeaderMap,
            client_sampling_params: Option<&serde_json::Map<String, serde_json::Value>>,
        ) -> Box<dyn GenerateFrameHook> {
            let mut frames = TopPFrames::logging(&self.log);
            frames.top_p = request.sampling_params.top_p;
            frames.started = serde_json::json!({
                "rid": request.rid.client_facing(),
                "header": headers.get("x-test").map(|v| v.to_str().unwrap()),
                "top_k": request.sampling_params.top_k,
                "client": client_sampling_params,
            });
            frames
        }
    }

    impl GenerateFrameHook for TopPFrames {
        fn annotate(&mut self, frame: &GenerateFrameInfo, keys: &mut GenerateFrameKeys) {
            assert_eq!(frame.finished, frame.decode_latency.is_some());
            keys.meta_info
                .insert("top_p".into(), serde_json::json!(self.top_p));
            if let Some(latency) = frame.decode_latency {
                keys.meta_info
                    .insert("decode_s".into(), serde_json::json!(latency.as_secs_f64()));
            }
            if std::mem::take(&mut self.first) {
                keys.frame.insert("first".into(), serde_json::json!(true));
            }
        }

        fn finished(&mut self, terminal: &GenerateTerminal<'_>) {
            self.log.lock().unwrap().push(serde_json::json!({
                "started": self.started,
                "completion_tokens": terminal.meta_info.completion_tokens,
                "queue_time": terminal.request_stats.map(|stats| stats["queue_time"].clone()),
                "decode_latency": terminal.decode_latency.map(|latency| latency.as_secs_f64()),
                "output_token_logprobs": terminal.output_token_logprobs,
            }));
        }

        fn failed(&mut self, status: StatusCode, message: &str) {
            self.log.lock().unwrap().push(serde_json::json!({
                "started": self.started,
                "failed": [status.as_u16(), message],
            }));
        }
    }

    /// The launch's generate validator refuses at every ingress before
    /// anything is submitted, a batch's valid items included: native
    /// `/generate` with its 400 (a stream's error frame), and the OpenAI
    /// routes with their 400, unary even for a stream, as Python answers the
    /// tokenizer manager's `ValueError` before the stream starts. A generate
    /// hook sees each native request, every item of a batch, fail once with
    /// the status and message the client gets.
    #[tokio::test]
    async fn generate_validator_refuses_every_ingress_before_submission() {
        let native = serde_json::json!({"code": 400, "message": "top_logprobs_num 2"});
        let native_stream = serde_json::json!({
            "code": 400,
            "message": "top_logprobs_num 2",
            "type": "invalid_request_error",
            "retryable": false,
        });
        let openai = serde_json::json!({
            "object": "error",
            "message": "top_logprobs_num 2",
            "type": "BadRequestError",
            "param": null,
            "code": 400,
        });
        let generate = |text: serde_json::Value, top_logprobs_num, stream| {
            serde_json::json!({
                "text": text,
                "stream": stream,
                "return_logprob": true,
                "top_logprobs_num": top_logprobs_num,
            })
        };
        let completion = |stream| {
            serde_json::json!({
                "model": "m",
                "prompt": [1, 2],
                "logprobs": 2,
                "max_tokens": 1,
                "stream": stream,
            })
        };
        // The last field: how many requests a generate hook sees fail, each
        // with the client's status and message (one per native batch item).
        for (uri, body, status, error, hook_failures) in [
            (
                "/generate",
                generate(
                    serde_json::json!(["x", "y"]),
                    serde_json::json!([1, 2]),
                    false,
                ),
                StatusCode::BAD_REQUEST,
                &native,
                2,
            ),
            (
                "/generate",
                generate(
                    serde_json::json!(["x", "y"]),
                    serde_json::json!([1, 2]),
                    true,
                ),
                StatusCode::OK,
                &native_stream,
                2,
            ),
            (
                "/generate",
                generate(serde_json::json!("x"), serde_json::json!(2), false),
                StatusCode::BAD_REQUEST,
                &native,
                1,
            ),
            (
                "/v1/completions",
                completion(false),
                StatusCode::BAD_REQUEST,
                &openai,
                0,
            ),
            (
                "/v1/completions",
                completion(true),
                StatusCode::BAD_REQUEST,
                &openai,
                0,
            ),
        ] {
            let hook = TopPHook::default();
            let (intake_tx, intake_rx) = flume::unbounded();
            let core = crate::api_server::handlers::CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    metadata: crate::api_server::handlers::CoreMetadata::default(),
                    metrics: None,
                    request_log: None,
                    peer_endpoints: Vec::new(),
                    generate_validator: Some(Arc::new(crate::api_server::core::TopLogprobsCap)),
                    abort_hook: None,
                },
            );
            let state = Arc::new(AppState {
                core,
                server_args: Arc::new(crate::message::config::ServerArgs {
                    served_model_name: "m".into(),
                    ..Default::default()
                }),
                generation_policy: GenerationPolicy::default(),
                chat_formatter: None,
                generate_hook: Some(Arc::new(hook.clone())),
                generate_body_hook: None,
                openai_chat: None,
            });
            let case = format!("{uri} {body}");
            let request = Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = routes()
                .merge(super::super::openai::routes())
                .with_state(state)
                .oneshot(request)
                .await
                .unwrap();
            assert_eq!(response.status(), status, "{case}");
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            let body = std::str::from_utf8(&body).unwrap();
            let first = body
                .strip_prefix("data: ")
                .unwrap_or(body)
                .lines()
                .next()
                .unwrap();
            assert_eq!(&parse(first)["error"], error, "{case}");
            assert!(
                intake_rx.is_empty(),
                "{case}: an item reached the scheduler"
            );
            let failed: Vec<_> = hook
                .log
                .lock()
                .unwrap()
                .iter()
                .map(|entry| entry["failed"].clone())
                .collect();
            assert_eq!(
                failed,
                vec![serde_json::json!([400, "top_logprobs_num 2"]); hook_failures],
                "{case}"
            );
        }
    }

    /// A model package's body hook: it notes what it saw of each body and
    /// answers with its own response when the `x-verdict` header asks,
    /// lowering `top_p` to 0.5 when it lets the body through, with
    /// `x-hook-ext` also setting [`HOOK_EXT`], with `x-hook-drop-ext`
    /// removing the outer layer's [`crate::GenerateExt`] and with
    /// `x-record-served` [`crate::RecordServedBody`], with `x-defer` a
    /// [`DeferredRefusal`] and with `x-context` a [`MmRequestContext`]; it
    /// estimates that edit
    /// adds the bytes an [`ExtraBytes`] in the request's extensions says.
    #[derive(Clone, Debug, Default)]
    struct VerdictHook {
        seen: Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
    }

    /// Inserted by an HTTP layer outside `/generate`.
    #[derive(Clone)]
    struct OuterMark(&'static str);

    /// Inserted on a request, as an outer layer would, for
    /// [`VerdictHook`]'s `extra_bytes`.
    #[derive(Clone)]
    struct ExtraBytes(usize);

    /// [`VerdictHook`]'s [`crate::GenerateExt`]: the msgpack map `{"k": false}`.
    const HOOK_EXT: &[u8] = b"\x81\xa1k\xc2";

    impl crate::GenerateBodyHook for VerdictHook {
        fn prepare(
            &self,
            body: &mut serde_json::Value,
            headers: &HeaderMap,
            extensions: &mut http::Extensions,
        ) -> Result<(), Response> {
            self.seen.lock().unwrap().push(serde_json::json!({
                "rid": body["rid"],
                "outer": extensions.get::<OuterMark>().map(|mark| mark.0),
                "thread": format!("{:?}", std::thread::current().id()),
            }));
            if headers.contains_key("x-verdict") {
                return Err(
                    (StatusCode::IM_A_TEAPOT, [("x-hook", "respond")], "as is").into_response()
                );
            }
            if headers.contains_key("x-hook-ext") {
                extensions.insert(crate::GenerateExt(HOOK_EXT.to_vec()));
            }
            if headers.contains_key("x-hook-drop-ext") {
                extensions.remove::<crate::GenerateExt>();
            }
            if headers.contains_key("x-record-served") {
                extensions.insert(crate::RecordServedBody);
            }
            if headers.contains_key("x-defer") {
                extensions.insert(DeferredRefusal::new(
                    (StatusCode::IM_A_TEAPOT, "deferred").into_response(),
                ));
            }
            if headers.contains_key("x-context") {
                extensions.insert(MmRequestContext(Arc::new("context")));
            }
            body["sampling_params"]["top_p"] = serde_json::json!(0.5);
            Ok(())
        }

        fn extra_bytes(&self, _: &HeaderMap, extensions: &http::Extensions) -> usize {
            extensions.get::<ExtraBytes>().map_or(0, |extra| extra.0)
        }
    }

    /// A body hook runs on `/generate`'s own parse, after the header
    /// overrides, with the extensions an outer layer inserted: inline for a
    /// small body, on the blocking pool for a large one, whose body limit
    /// still holds, or for a small one the hook says it adds enough to,
    /// counted as the body's own bytes are. Its edit reaches the submitted
    /// request, while a generate hook still sees the client's
    /// `sampling_params`; so does the request's [`crate::GenerateExt`] as the
    /// hook leaves it, an outer layer's, the hook's in its place or none, and
    /// a batch body the hook gives one is refused as the server's error. The
    /// crash dump keeps the body as received, or as served when the hook sets
    /// [`crate::RecordServedBody`]. Its response, even to a streamed body, is
    /// answered as it is, with nothing submitted.
    #[tokio::test]
    async fn generate_body_hook_checks_and_edits_the_parsed_body() {
        let body_hook = VerdictHook::default();
        let top_p_hook = TopPHook::default();
        let (intake_tx, intake_rx) = flume::unbounded();
        let core = crate::api_server::handlers::CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                request_log: Some(crate::api_server::core::RequestLog::for_test(None, true)),
                peer_endpoints: Vec::new(),
                generate_validator: None,
                abort_hook: None,
            },
        );
        let state = Arc::new(AppState {
            core,
            server_args: Arc::new(crate::message::config::ServerArgs {
                enable_request_header_overrides: true,
                ..Default::default()
            }),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: Some(Arc::new(top_p_hook.clone())),
            generate_body_hook: Some(Arc::new(body_hook.clone())),
            openai_chat: None,
        });
        let app = routes()
            .layer(Extension(OuterMark("outer")))
            .layer(Extension(crate::GenerateExt(TEST_EXT.to_vec())))
            .layer(axum::extract::DefaultBodyLimit::max(256 << 10))
            .with_state(state.clone());
        // `asks` name the headers that ask the hook for something; `extra` is
        // the bytes it says it adds.
        let send = |method: &'static str, asks: &'static [&'static str], extra, body: String| {
            let mut request = Request::builder()
                .method(method)
                .uri("/generate")
                .header("content-type", "application/json")
                .header("x-override-rid", "from-header")
                .extension(ExtraBytes(extra));
            for ask in asks {
                request = request.header(*ask, "1");
            }
            let request = request.body(Body::from(body)).unwrap();
            let app = app.clone();
            async move {
                let response = app.oneshot(request).await.unwrap();
                let status = response.status();
                let hook_header = response.headers().get("x-hook").cloned();
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                    .await
                    .unwrap();
                (
                    status,
                    hook_header,
                    String::from_utf8(bytes.to_vec()).unwrap(),
                )
            }
        };
        let answer = || async {
            let TmEvent::Intake {
                mut request,
                admission,
            } = intake_rx.recv_async().await.unwrap()
            else {
                panic!("expected an intake");
            };
            assert!(admission.try_accept());
            let RequestKind::Generate(generate) = &mut request.kind else {
                panic!("/generate must submit a generation request");
            };
            let ext = generate.ext.take().map(|crate::GenerateExt(ext)| ext);
            request.sink.try_send(done(0, "ok")).unwrap();
            ext
        };
        let ids = |count: usize| serde_json::Value::from(vec![7; count]);
        let test_thread = format!("{:?}", std::thread::current().id());

        // Let through: a small body inline, keeping the outer layer's ext and
        // dumped as received; a large one (also by PUT) on the blocking pool,
        // with the hook's ext and dumped as served; a small one whose
        // hook says it adds bytes up to the inline limit (`Some(0)`, inline)
        // or one past it (`Some(1)`, on the blocking pool); and a small one
        // whose hook removes the outer layer's ext.
        let client_sampling_params = serde_json::json!({"top_p": 0.9, "max_new_tokens": 1});
        for (item, (method, ids, topped, inline, asks, ext, dumped_top_p)) in [
            ("POST", ids(2), None, true, &[][..], Some(TEST_EXT), 0.9),
            (
                "PUT",
                ids(40 << 10),
                None,
                false,
                &["x-hook-ext", "x-record-served"][..],
                Some(HOOK_EXT),
                0.5,
            ),
            ("POST", ids(2), Some(0), true, &[][..], Some(TEST_EXT), 0.9),
            ("POST", ids(2), Some(1), false, &[][..], Some(TEST_EXT), 0.9),
            (
                "POST",
                ids(2),
                None,
                true,
                &["x-hook-drop-ext"][..],
                None,
                0.9,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let body = serde_json::json!({
                "input_ids": ids,
                "sampling_params": client_sampling_params,
            })
            .to_string();
            let extra = topped.map_or(0, |past| INLINE_MAX_BYTES + past - body.len());
            assert_eq!(body.len() + extra > INLINE_MAX_BYTES, !inline);
            let ((status, _, text), submitted_ext) =
                tokio::join!(send(method, asks, extra, body), answer());
            assert_eq!(status, StatusCode::OK, "{method}: {text}");
            assert_eq!(submitted_ext.as_deref(), ext, "{method}");
            assert_eq!(parse(&text)["meta_info"]["top_p"], 0.5, "{method}");
            let started = top_p_hook.log.lock().unwrap().pop().unwrap()["started"].clone();
            assert_eq!(started["rid"], "from-header", "{method}");
            assert_eq!(started["client"], client_sampling_params, "{method}");
            let seen = body_hook.seen.lock().unwrap().pop().unwrap();
            assert_eq!(seen["rid"], "from-header", "{method}");
            assert_eq!(seen["outer"], "outer", "{method}");
            assert_eq!(seen["thread"] == test_thread.as_str(), inline, "{method}");
            let dump: serde_json::Value =
                serde_json::from_slice(&state.core.crash_dump_snapshot().unwrap()).unwrap();
            let body = &dump["bodies"][dump["finished"][item]["body"].to_string()];
            assert_eq!(body["rid"], "from-header", "{method}");
            assert_eq!(body["sampling_params"]["top_p"], dumped_top_p, "{method}");
        }

        // The hook's own response, to a streamed body too, as it is.
        let streamed = serde_json::json!({"input_ids": [1], "stream": true}).to_string();
        let (status, hook_header, text) = send("POST", &["x-verdict"], 0, streamed).await;
        assert_eq!(status, StatusCode::IM_A_TEAPOT);
        assert_eq!(hook_header.unwrap(), "respond");
        assert_eq!(text, "as is");
        assert_eq!(body_hook.seen.lock().unwrap().drain(..).count(), 1);
        // A batch body the hook gives an ext, with no outer layer's: the
        // server's error, as for an outer layer's.
        let request = Request::builder()
            .method("POST")
            .uri("/generate")
            .header("content-type", "application/json")
            .header("x-hook-ext", "1")
            .body(Body::from(r#"{"input_ids": [[1], [2]]}"#))
            .unwrap();
        let response = tokio::select! {
            response = routes().with_state(state.clone()).oneshot(request) => response.unwrap(),
            _ = intake_rx.recv_async() => panic!("a batch with a GenerateExt was submitted"),
        };
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap();
        assert_eq!(
            parse(std::str::from_utf8(&bytes).unwrap())["error"]["message"],
            "a batch /generate body cannot carry a GenerateExt"
        );
        assert_eq!(body_hook.seen.lock().unwrap().drain(..).count(), 1);
        // Over the body limit: refused before the hook runs (which would
        // answer it otherwise).
        let over_limit = serde_json::json!({"input_ids": ids(150 << 10)}).to_string();
        let (status, _, text) = send("POST", &["x-verdict"], 0, over_limit).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
        assert!(text.contains("length limit exceeded"), "{text}");
        assert!(body_hook.seen.lock().unwrap().is_empty());
        assert!(intake_rx.is_empty(), "a request was submitted");
        assert!(top_p_hook.log.lock().unwrap().is_empty());
    }

    /// A hook's deferred refusal answers a body only once it decoded, so a
    /// body the decode refuses gets the decode's answer. Its MM context, and
    /// the body as received, reach a single request with media, and no batch
    /// item.
    #[tokio::test]
    async fn deferred_refusals_and_mm_ingress_follow_the_decode() {
        let (intake_tx, intake_rx) = flume::unbounded();
        let core = crate::api_server::handlers::CoreHandle::new(
            intake_tx,
            flume::unbounded().0,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                request_log: None,
                peer_endpoints: Vec::new(),
                generate_validator: None,
                abort_hook: None,
            },
        );
        let state = Arc::new(AppState {
            core,
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: Some(Arc::new(VerdictHook::default())),
            openai_chat: None,
        });
        let received = ReceivedBody::new(bytes::Bytes::from_static(b"as sent"), None);
        let app = routes().layer(Extension(received)).with_state(state);
        let send = |asks: &'static [&'static str], body: serde_json::Value| {
            let mut request = Request::builder()
                .method("POST")
                .uri("/generate")
                .header("content-type", "application/json");
            for ask in asks {
                request = request.header(*ask, "1");
            }
            app.clone()
                .oneshot(request.body(Body::from(body.to_string())).unwrap())
        };

        let undecodable = serde_json::json!({"input_ids": [1], "sampling_params": {"top_k": "x"}});
        let response = send(&["x-defer"], undecodable).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let response = send(&["x-defer"], serde_json::json!({"input_ids": [1]}))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::IM_A_TEAPOT);
        assert!(intake_rx.is_empty(), "a refused request was submitted");

        let ingress = |request: &crate::message::request::Request| {
            let RequestKind::Generate(generate) = &request.kind else {
                panic!("/generate must submit a generation request");
            };
            let ingress = &generate.mm.as_ref().unwrap().ingress;
            (
                ingress
                    .context()
                    .map(|context| *context.downcast_ref::<&str>().unwrap()),
                ingress.received_body().map(|body| body.bytes().clone()),
            )
        };
        for (body, items, expected) in [
            (
                serde_json::json!({"input_ids": [1], "image_data": "aGk="}),
                1,
                (Some("context"), Some(bytes::Bytes::from_static(b"as sent"))),
            ),
            (
                serde_json::json!({"input_ids": [[1], [2]], "image_data": ["aGk=", "aGk="]}),
                2,
                (None, None),
            ),
        ] {
            let response = tokio::spawn(send(&["x-context"], body.clone()));
            for _ in 0..items {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("expected an intake");
                };
                assert!(admission.try_accept());
                assert_eq!(ingress(&request), expected, "{body}");
                request.sink.try_send(done(0, "ok")).unwrap();
            }
            assert_eq!(response.await.unwrap().unwrap().status(), StatusCode::OK);
        }
    }

    /// A hook's keys reach every native frame of every request — unary,
    /// cumulative and incremental streams, single and batch — each request's
    /// hook started from its own sampling params, with the scheduler's decode
    /// latency for a unary request and this frontend's for a streamed one;
    /// without a hook the frames are the schema's. A finished request's stats
    /// reach its terminal frame only, after the schema's keys and before the
    /// hook's, with the decode throughput when metrics are on; a request whose
    /// terminal output carries no stats (an older scheduler) reports neither.
    /// The hook starts from each item's request, the HTTP headers and the
    /// sampling params the client sent for it (without the launch-time
    /// preferred ones), and sees each terminal frame once. An HTTP layer's
    /// earlier [`crate::RequestStart`] lengthens every terminal `e2e_latency`
    /// but neither decode latency. Every frame carries the listener's DP rank
    /// (null without data parallelism), a status abort's terminal stream frame
    /// included.
    #[tokio::test]
    async fn generate_hook_keys_reach_every_frame() {
        for (stream, incremental, hook, batch, metrics) in [
            (false, false, true, true, true),
            (false, false, false, false, false),
            (true, false, true, true, false),
            (true, false, false, false, true),
            (true, true, true, true, true),
            (true, true, false, false, true),
        ] {
            // A hooked case also runs as DP rank 1, which frames report; the
            // rest without DP, whose frames report null.
            let dp_rank: u32 = if hook { 1 } else { 0 };
            let server_args = crate::message::config::ServerArgs {
                incremental_streaming_output: incremental,
                metrics: metrics.then(|| crate::message::config::MetricsConfig {
                    multiproc_dir: String::new(),
                    labels: Default::default(),
                    priority_label: false,
                    bucket_time_to_first_token: None,
                    bucket_inter_token_latency: None,
                    bucket_e2e_request_latency: None,
                    bucket_prompt_tokens: None,
                    bucket_generation_tokens: None,
                    mount_metrics_route: true,
                }),
                preferred_sampling_params: Some(crate::message::config::PreferredSamplingParams(
                    serde_json::json!({"top_k": 7}),
                )),
                deployment_info: crate::message::config::DeploymentInfo {
                    dp_size: if hook { 2 } else { 1 },
                    dp_rank: Some(dp_rank),
                    ..Default::default()
                },
                ..Default::default()
            };
            let (intake_tx, intake_rx) = flume::unbounded();
            let core = crate::api_server::handlers::CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::from(&server_args),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            );
            let top_p_hook = TopPHook::default();
            let state = Arc::new(AppState {
                core,
                server_args: Arc::new(server_args),
                generation_policy: GenerationPolicy::default(),
                chat_formatter: None,
                generate_hook: hook
                    .then(|| Arc::new(top_p_hook.clone()) as Arc<dyn crate::GenerateHook>),
                generate_body_hook: None,
                openai_chat: None,
            });
            let items = if batch { 2 } else { 1 };
            // Every item's delta, then every terminal: a stream emits two
            // frames per item. The first item's terminal output carries its
            // stats.
            let responder = tokio::spawn(async move {
                let mut sinks = Vec::new();
                for _ in 0..items {
                    let TmEvent::Intake { request, admission } =
                        intake_rx.recv_async().await.unwrap()
                    else {
                        panic!("expected a generation intake");
                    };
                    assert!(admission.try_accept());
                    sinks.push((request.rid.clone(), request.sink.clone()));
                }
                // One output token logprob per output.
                let logprob = || crate::message::response::ChunkExtras {
                    out_lp_val: vec![-0.5],
                    out_lp_idx: vec![1],
                    ..Default::default()
                };
                for (rid, sink) in &sinks {
                    let ResponseItem::Frame(mut chunk) = frame(0, "a") else {
                        unreachable!()
                    };
                    chunk.rid = rid.clone();
                    chunk.extras = Some(Box::new(logprob()));
                    sink.try_send(ResponseItem::Frame(chunk)).unwrap();
                }
                // A streamed item's decode latency runs from this frontend's
                // first output, so let the stream take that first.
                tokio::time::sleep(Duration::from_millis(2)).await;
                for (item, (rid, sink)) in sinks.iter().enumerate() {
                    let ResponseItem::Done(mut chunk) = done(0, "b") else {
                        unreachable!()
                    };
                    chunk.rid = rid.clone();
                    // A streamed batch's second item ends on a status abort,
                    // still a frame.
                    if stream && item == 1 {
                        chunk.finish_reason = serde_json::from_value(serde_json::json!({
                            "type": "abort",
                            "message": "Aborted",
                            "status_code": 500,
                            "err_type": null
                        }))
                        .unwrap();
                    }
                    let mut stats = serde_json::Map::new();
                    stats.insert("num_retractions".into(), serde_json::json!(1));
                    stats.insert("queue_time".into(), serde_json::json!(0.5));
                    let extras = crate::message::response::ChunkExtras {
                        // The scheduler times non-streaming requests only.
                        decode_latency: (!stream).then_some(0.25),
                        request_stats: (item == 0).then(|| RequestStats(stats)),
                        ..logprob()
                    };
                    chunk.extras = Some(Box::new(extras));
                    sink.try_send(ResponseItem::Done(chunk)).unwrap();
                }
            });
            let (text, sampling_params) = if batch {
                (
                    serde_json::json!(["x", "y"]),
                    serde_json::json!([{"top_p": 0.5}, {"top_p": 0.25}]),
                )
            } else {
                (serde_json::json!("x"), serde_json::json!({"top_p": 0.5}))
            };
            let body = serde_json::json!({
                "rid": "r",
                "text": text,
                "stream": stream,
                "sampling_params": sampling_params,
            });
            let layer_work = Duration::from_secs(5);
            let request = Request::builder()
                .method("POST")
                .uri("/generate")
                .header("content-type", "application/json")
                .header("x-test", "v")
                .extension(crate::RequestStart(
                    Instant::now().checked_sub(layer_work).unwrap(),
                ))
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = routes().with_state(state).oneshot(request).await.unwrap();
            if stream {
                assert_eq!(
                    response.headers()["content-type"],
                    crate::utils::response::SSE_CONTENT_TYPE
                );
            }
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            responder.await.unwrap();
            let body = std::str::from_utf8(&body).unwrap();
            let frames: Vec<serde_json::Value> = if stream {
                body.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(parse)
                    .collect()
            } else if batch {
                parse(body).as_array().unwrap().clone()
            } else {
                vec![parse(body)]
            };

            let case = format!(
                "stream={stream} incremental={incremental} hook={hook} batch={batch} metrics={metrics} dp_rank={dp_rank}"
            );
            // A stream takes each delta before its terminal output arrives.
            assert_eq!(frames.len(), items * if stream { 2 } else { 1 }, "{case}");
            let mut seen = [0usize; 2];
            for (position, frame) in frames.iter().enumerate() {
                // A unary batch is an array in request order, without `index`;
                // a single request has none either.
                let index = frame["index"]
                    .as_u64()
                    .map_or(if batch { position } else { 0 }, |i| i as usize);
                let meta = frame["meta_info"].as_object().unwrap();
                let terminal = !meta["finish_reason"].is_null();
                assert_eq!(
                    meta.get("dp_rank"),
                    Some(&serde_json::json!(hook.then_some(dp_rank))),
                    "{case}"
                );
                let keys: Vec<&str> = meta.keys().map(String::as_str).collect();
                let e2e_latency = meta.get("e2e_latency").and_then(serde_json::Value::as_f64);
                assert_eq!(e2e_latency.is_some(), terminal, "{case}");
                if let Some(e2e_latency) = e2e_latency {
                    assert!(
                        e2e_latency >= layer_work.as_secs_f64(),
                        "{case}: {e2e_latency}"
                    );
                }
                let stats = terminal && index == 0;
                assert_eq!(meta.get("num_retractions").is_some(), stats, "{case}");
                assert_eq!(
                    meta.get("decode_throughput").is_some(),
                    stats && metrics,
                    "{case}"
                );
                if stats {
                    let at = keys
                        .iter()
                        .position(|key| *key == "num_retractions")
                        .unwrap();
                    assert_eq!(
                        keys[at..at + 2],
                        ["num_retractions", "queue_time"],
                        "{case}"
                    );
                    assert_eq!(meta["queue_time"], 0.5, "{case}");
                    if metrics {
                        assert_eq!(keys[at + 2], "decode_throughput", "{case}");
                        // Two tokens, 0.25 s apart by the scheduler's clock.
                        if !stream {
                            assert_eq!(meta["decode_throughput"], 4.0, "{case}");
                        }
                    }
                }
                if !hook {
                    assert!(meta.get("top_p").is_none() && frame.get("first").is_none());
                    continue;
                }
                assert_eq!(meta["top_p"], [0.5, 0.25][index], "{case}");
                assert_eq!(frame.get("first").is_some(), seen[index] == 0, "{case}");
                assert_eq!(meta.get("decode_s").is_some(), terminal, "{case}");
                if terminal && !stream {
                    assert_eq!(meta["decode_s"], 0.25, "{case}");
                }
                // A streamed request's decode latency runs from its first
                // output, which the layer's work came before.
                if terminal && stream {
                    let decode_s = meta["decode_s"].as_f64().unwrap();
                    assert!(
                        e2e_latency.unwrap() - decode_s >= layer_work.as_secs_f64(),
                        "{case}: {e2e_latency:?} - {decode_s}"
                    );
                }
                if stats {
                    let stats_at = keys.iter().position(|key| *key == "num_retractions");
                    let hook_at = keys.iter().position(|key| *key == "top_p");
                    assert!(stats_at < hook_at, "{case}");
                }
                seen[index] += 1;
            }
            let mut log = std::mem::take(&mut *top_p_hook.log.lock().unwrap());
            if !hook {
                assert!(log.is_empty(), "{case}");
                continue;
            }
            log.sort_by_key(|entry| entry["started"]["rid"].as_str().unwrap().to_owned());
            assert_eq!(log.len(), items, "{case}");
            for (item, entry) in log.iter().enumerate() {
                let rid = if batch {
                    format!("r_{item}")
                } else {
                    "r".into()
                };
                let client = if batch {
                    sampling_params[item].clone()
                } else {
                    sampling_params.clone()
                };
                let expected = serde_json::json!({
                    "started": {"rid": rid, "header": "v", "top_k": 7, "client": client},
                    // Two tokens, one per output.
                    "completion_tokens": 2,
                    "queue_time": (item == 0).then_some(0.5),
                    "decode_latency": entry["decode_latency"],
                    // Both outputs', though an incremental terminal frame
                    // carries only its own.
                    "output_token_logprobs": 2,
                });
                assert_eq!(entry, &expected, "{case}");
                if !stream {
                    assert_eq!(entry["decode_latency"], 0.25, "{case}");
                }
            }
        }
    }

    /// Every frame carries the prompt ids intake left, exactly when the
    /// request asked for them, as Python's `return_prompt_token_ids` does:
    /// each frame of a stream (cumulative or incremental, a status abort's
    /// included), a unary response, and each item of a batch with its own
    /// ids, after the frame's other keys.
    #[tokio::test]
    async fn requested_prompt_ids_ride_every_frame() {
        for (stream, incremental, batch, requested) in [
            (false, false, false, true),
            (false, false, true, true),
            (true, false, false, true),
            (true, false, true, true),
            (true, true, true, true),
            (false, false, true, false),
            (true, false, true, false),
        ] {
            let server_args = crate::message::config::ServerArgs {
                incremental_streaming_output: incremental,
                ..Default::default()
            };
            let (intake_tx, intake_rx) = flume::unbounded();
            let core = crate::api_server::handlers::CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                crate::api_server::handlers::CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: crate::api_server::handlers::CoreMetadata::from(&server_args),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                    thread_panics: Default::default(),
                },
            );
            let state = Arc::new(AppState {
                core,
                server_args: Arc::new(server_args),
                generation_policy: GenerationPolicy::default(),
                chat_formatter: None,
                generate_hook: None,
                generate_body_hook: None,
                openai_chat: None,
            });
            let items = if batch { 2 } else { 1 };
            let responder = tokio::spawn(async move {
                let mut sinks = Vec::new();
                for _ in 0..items {
                    let TmEvent::Intake { request, admission } =
                        intake_rx.recv_async().await.unwrap()
                    else {
                        panic!("expected a generation intake");
                    };
                    assert!(admission.try_accept());
                    let RequestKind::Generate(generate) = &request.kind else {
                        panic!("/generate must submit a generation request");
                    };
                    assert_eq!(generate.prompt_token_ids.is_some(), requested);
                    // What intake does as it pushes the request.
                    generate.report_prompt_token_ids();
                    sinks.push((request.rid.clone(), request.sink.clone()));
                }
                for (rid, sink) in &sinks {
                    let ResponseItem::Frame(mut chunk) = frame(0, "a") else {
                        unreachable!()
                    };
                    chunk.rid = rid.clone();
                    sink.try_send(ResponseItem::Frame(chunk)).unwrap();
                }
                tokio::time::sleep(Duration::from_millis(2)).await;
                for (item, (rid, sink)) in sinks.iter().enumerate() {
                    let ResponseItem::Done(mut chunk) = done(0, "b") else {
                        unreachable!()
                    };
                    chunk.rid = rid.clone();
                    // A streamed batch's second item ends on a status abort,
                    // still a frame.
                    if stream && item == 1 {
                        chunk.finish_reason = serde_json::from_value(serde_json::json!({
                            "type": "abort",
                            "message": "Aborted",
                            "status_code": 500,
                            "err_type": null
                        }))
                        .unwrap();
                    }
                    sink.try_send(ResponseItem::Done(chunk)).unwrap();
                }
            });
            let prompts = [serde_json::json!([1, 2]), serde_json::json!([3, 4, 5])];
            let input_ids = if batch {
                serde_json::json!(prompts)
            } else {
                prompts[0].clone()
            };
            let body = serde_json::json!({
                "input_ids": input_ids,
                "stream": stream,
                "return_prompt_token_ids": requested,
            });
            let request = Request::builder()
                .method("POST")
                .uri("/generate")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = routes().with_state(state).oneshot(request).await.unwrap();
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            responder.await.unwrap();
            let body = std::str::from_utf8(&body).unwrap();
            let frames: Vec<serde_json::Value> = if stream {
                body.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(parse)
                    .collect()
            } else if batch {
                parse(body).as_array().unwrap().clone()
            } else {
                vec![parse(body)]
            };

            let case = format!(
                "stream={stream} incremental={incremental} batch={batch} requested={requested}"
            );
            assert_eq!(frames.len(), items * if stream { 2 } else { 1 }, "{case}");
            for (position, frame) in frames.iter().enumerate() {
                let index = frame["index"]
                    .as_u64()
                    .map_or(if batch { position } else { 0 }, |i| i as usize);
                assert_eq!(
                    frame.get("prompt_token_ids"),
                    requested.then_some(&prompts[index]),
                    "{case}: {frame}"
                );
                if requested {
                    let keys: Vec<&str> = frame
                        .as_object()
                        .unwrap()
                        .keys()
                        .map(String::as_str)
                        .collect();
                    assert_eq!(keys.last(), Some(&"prompt_token_ids"), "{case}");
                }
            }
        }
    }

    /// Consumes `probe`; each frame reports the new values it saw as `seen`.
    #[derive(Debug)]
    struct ProbeConsumer;

    struct ProbeFrames;

    impl crate::GenerateHook for ProbeConsumer {
        fn start(
            &self,
            _: &GenerateRequest,
            _: &HeaderMap,
            _: Option<&serde_json::Map<String, serde_json::Value>>,
        ) -> Box<dyn GenerateFrameHook> {
            Box::new(ProbeFrames)
        }

        fn consumes_customized_info_key(&self, key: &str) -> bool {
            key == "probe"
        }
    }

    impl GenerateFrameHook for ProbeFrames {
        fn annotate(&mut self, frame: &GenerateFrameInfo<'_>, keys: &mut GenerateFrameKeys) {
            let seen = frame
                .customized_info
                .iter()
                .map(|&(key, values)| (key.to_owned(), serde_json::json!(values)))
                .collect();
            keys.meta_info
                .insert("seen".into(), serde_json::Value::Object(seen));
        }
    }

    /// One request's native frames for its runtime outputs, fed one at a
    /// time: a stream's, or a unary response's one.
    async fn native_frames(
        outputs: &[ChunkEvent],
        mode: &str,
        hook: bool,
    ) -> Vec<serde_json::Value> {
        let (tx, rx) = mpsc::channel(outputs.len());
        let (mut call, mut request) = timed_call(1, rx);
        if hook {
            request.hook = Some(RequestHook {
                hook: Arc::new(ProbeConsumer),
                frames: Box::new(ProbeFrames),
            });
        }
        let items = outputs.iter().cloned().map(|output| {
            if output.finish_reason.is_some() {
                ResponseItem::Done(output)
            } else {
                ResponseItem::Frame(output)
            }
        });
        if mode == "non_streaming" {
            for item in items {
                tx.send(item).await.unwrap();
            }
            let (_, item) = drain_unary(&mut call, "rid", request).await;
            return vec![serde_json::to_value(&item).unwrap()];
        }
        let stream = generation_event_stream(vec![(call, request)], mode == "incremental", false);
        futures::pin_mut!(stream);
        let mut frames = Vec::new();
        for item in items {
            tx.send(item).await.unwrap();
            frames.push(parse(&stream.next().await.unwrap()));
        }
        frames
    }

    /// Native frames report the scheduler's `customized_info` as Python's
    /// TokenizerManager does (`testdata/customized_info.json`, built by
    /// `build_rust_customized_info_fixture` from Python's frames): a
    /// cumulative stream's running lists of every key so far, even on a frame
    /// whose output lacked it (a scheduler abort), an incremental stream's own
    /// values of its output's keys, a unary response's terminal keys with all
    /// their values, in the scheduler's key order. Where Python's incremental
    /// slicing loses values (`python_incremental`), each frame reports its
    /// own. A hook that consumes a key hides it on every frame, and sees
    /// exactly the fixture's `hook_inputs`: each value once.
    #[tokio::test]
    async fn customized_info_matches_python() {
        use crate::message::response::{for_each_chunk, frame_decode_batch_cols};

        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/customized_info.json")).unwrap();
        let bytes = |hex: &serde_json::Value| -> Vec<u8> {
            let hex = hex.as_str().unwrap();
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        };
        let mut outputs = std::collections::HashMap::<String, Vec<ChunkEvent>>::new();
        for frame in fixture["frames"].as_array().unwrap() {
            let framed =
                frame_decode_batch_cols(&bytes(&frame["header"]), &[&bytes(&frame["data"])]);
            let decoded = for_each_chunk(&framed.slice(1..), |output| {
                let rid = output.rid.as_str().to_owned();
                outputs.entry(rid).or_default().push(output);
            });
            assert!(decoded.ok);
        }
        let entries =
            |object: &serde_json::Value, keys: &[&str]| -> Vec<(String, serde_json::Value)> {
                object
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(key, _)| keys.contains(&key.as_str()))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect()
            };

        const KEYS: &[&str] = &["probe", "aux", "score"];
        for (rid, modes) in fixture["meta_info"].as_object().unwrap() {
            for (mode, expected) in modes.as_object().unwrap() {
                let expected = expected.as_array().unwrap();
                let case = format!("{rid} {mode}");
                let frames = native_frames(&outputs[rid], mode, false).await;
                assert_eq!(frames.len(), expected.len(), "{case}");
                for (frame, expected) in frames.iter().zip(expected) {
                    assert_eq!(
                        entries(&frame["meta_info"], KEYS),
                        entries(expected, KEYS),
                        "{case}"
                    );
                }

                let hook_inputs = fixture["hook_inputs"][rid][mode].as_array().unwrap();
                let frames = native_frames(&outputs[rid], mode, true).await;
                assert_eq!(frames.len(), hook_inputs.len(), "{case}");
                for (i, ((frame, expected), inputs)) in
                    frames.iter().zip(expected).zip(hook_inputs).enumerate()
                {
                    let meta = &frame["meta_info"];
                    assert!(meta.get("probe").is_none(), "{case}");
                    assert_eq!(
                        entries(meta, &["aux", "score"]),
                        entries(expected, &["aux", "score"]),
                        "{case}"
                    );
                    let inputs: serde_json::Map<String, serde_json::Value> = inputs
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|pair| (pair[0].as_str().unwrap().to_owned(), pair[1].clone()))
                        .collect();
                    let seen = meta["seen"].as_object().unwrap();
                    assert_eq!(
                        seen.keys().collect::<Vec<_>>(),
                        inputs.keys().collect::<Vec<_>>(),
                        "{case} {i}"
                    );
                    assert_eq!(seen, &inputs, "{case} {i}");
                }
            }
        }
    }

    /// A runtime output carrying `customized_info` (key, values), terminal
    /// when `finished`.
    fn customized(rid: u64, info: &[(&str, serde_json::Value)], finished: bool) -> ResponseItem {
        let customized_info = crate::message::response::CustomizedInfo(
            info.iter()
                .map(|(key, values)| (Arc::from(*key), values.as_array().unwrap().clone()))
                .collect(),
        );
        let ResponseItem::Done(mut output) = done(rid, "t") else {
            unreachable!()
        };
        if !finished {
            output.finish_reason = None;
        }
        output.extras = (!customized_info.is_empty()).then(|| {
            Box::new(crate::message::response::ChunkExtras {
                customized_info,
                ..Default::default()
            })
        });
        if finished {
            ResponseItem::Done(output)
        } else {
            ResponseItem::Frame(output)
        }
    }

    /// A cumulative stream that coalesces outputs still reports every key
    /// surfaced so far when the last output lacked it, but never one the hook
    /// consumes; the hook sees every value once, on the frame after it
    /// arrives.
    #[tokio::test]
    async fn coalesced_frames_catch_up_on_customized_info() {
        use serde_json::json;

        let (tx, rx) = mpsc::channel(8);
        let (call, mut request) = timed_call(1, rx);
        request.hook = Some(RequestHook {
            hook: Arc::new(ProbeConsumer),
            frames: Box::new(ProbeFrames),
        });
        let stream = generation_event_stream(vec![(call, request)], false, false);
        futures::pin_mut!(stream);

        // Both before the stream polls, the second without the keys.
        let first = [("probe", json!([1])), ("aux", json!(["x"]))];
        tx.send(customized(1, &first, false)).await.unwrap();
        tx.send(customized(1, &[], false)).await.unwrap();
        let meta = parse(&stream.next().await.unwrap())["meta_info"].take();
        assert_eq!(meta["aux"], json!(["x"]));
        assert!(meta.get("probe").is_none());
        assert_eq!(meta["seen"], json!({"probe": [1], "aux": ["x"]}));

        // A frame whose output lacks the keys: the hook sees them, with no new
        // values.
        tx.send(customized(1, &[], false)).await.unwrap();
        let meta = parse(&stream.next().await.unwrap())["meta_info"].take();
        assert_eq!(meta["aux"], json!(["x"]));
        assert!(meta.get("probe").is_none());
        assert_eq!(meta["seen"], json!({"probe": [], "aux": []}));

        let last = [("probe", json!([2])), ("aux", json!(["y"]))];
        tx.send(customized(1, &last, true)).await.unwrap();
        let meta = parse(&stream.next().await.unwrap())["meta_info"].take();
        assert_eq!(meta["aux"], json!(["x", "y"]));
        assert!(meta.get("probe").is_none());
        assert_eq!(meta["seen"], json!({"probe": [2], "aux": ["y"]}));
    }

    /// A `customized_info` key that repeats a key the schema, the request's
    /// stats or the hook writes gives way, so `meta_info` never has a key
    /// twice; the hook still sees it. `SCHEMA_META_INFO_KEYS` names every key
    /// the schema writes.
    #[tokio::test]
    async fn repeated_customized_info_keys_give_way() {
        use serde_json::json;

        let every = api::GenerateMetaInfo {
            id: String::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            finish_reason: None,
            output_token_logprobs: Some(Default::default()),
            input_token_logprobs: Some(Default::default()),
            output_top_logprobs: vec![Default::default()],
            input_top_logprobs: vec![Default::default()],
            output_token_ids_logprobs: vec![Default::default()],
            input_token_ids_logprobs: vec![Default::default()],
            hidden_states: vec![Default::default()],
            e2e_latency: Some(0.0),
            cached_tokens: 0,
            reasoning_tokens: 0,
            output_token_logprobs_length: Some(0),
            weight_version: Some(String::new()),
            weight_versions: vec![Default::default()],
            image_tokens: Some(1),
            audio_tokens: Some(1),
            video_tokens: Some(1),
            cached_tokens_details: Some(Default::default()),
            dp_rank: Some(0),
        };
        let keys: Vec<String> = serde_json::to_value(&every)
            .unwrap()
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        assert_eq!(keys, SCHEMA_META_INFO_KEYS);

        let (tx, rx) = mpsc::channel(1);
        let (mut call, mut request) = timed_call(1, rx);
        let submitted = GenerateRequest {
            sampling_params: serde_json::from_value(json!({})).unwrap(),
            ..Default::default()
        };
        let hook = TopPHook::default();
        request.hook = Some(RequestHook {
            frames: hook.start(&submitted, &HeaderMap::new(), None),
            hook: Arc::new(hook),
        });
        let info = [
            ("id", json!([1])),
            ("top_p", json!([2])),
            ("queue_time", json!([4])),
            ("kept", json!([3])),
        ];
        let ResponseItem::Done(mut terminal) = customized(1, &info, true) else {
            unreachable!()
        };
        let stats = serde_json::Map::from_iter([("queue_time".into(), json!(0.5))]);
        terminal.extras.as_mut().unwrap().request_stats = Some(RequestStats(stats));
        tx.send(ResponseItem::Done(terminal)).await.unwrap();
        let (_, item) = drain_unary(&mut call, "rid", request).await;
        let text = json_string(&item);
        assert_eq!(text.matches(r#""id":"#).count(), 1, "{text}");
        assert_eq!(text.matches(r#""top_p":"#).count(), 1, "{text}");
        assert_eq!(text.matches(r#""queue_time":"#).count(), 1, "{text}");
        let meta = &parse(&text)["meta_info"];
        assert_eq!(meta["id"], "rid");
        assert_eq!(meta["top_p"], 1.0);
        assert_eq!(meta["queue_time"], 0.5);
        assert_eq!(meta["kept"], json!([3]));
    }

    /// Selector fields give way to existing model and scheduler metadata across frames.
    #[tokio::test]
    async fn prompt_columns_respect_existing_meta_fields_across_frames() {
        use crate::message::response::{CustomizedInfo, RequestStats};
        use serde_json::json;
        let (_tx, rx) = mpsc::channel(1);
        let (_call, mut state) = timed_call(1, rx);
        state.top_logprobs = TopLogprobKeys::new(true, 2, Default::default());
        let (_, events) = crate::api_server::core::frame_metadata_case("prompt_columns");
        let mut first = CoreOutput::from(
            events
                .into_iter()
                .find(|e| e.rid.as_str() == "other")
                .unwrap(),
        );
        first.extras.as_mut().unwrap().customized_info = CustomizedInfo(vec![(
            Arc::from("input_entropy"),
            vec![json!("model value")],
        )]);
        state.observe(&mut first);
        let first = json_string(&state.frame(first, FrameMode::Incremental, "other", None, None));
        assert_eq!(first.matches(r#""input_entropy":"#).count(), 1);
        assert_eq!(
            parse(&first)["meta_info"]["input_entropy"],
            json!(["model value"])
        );
        let mut terminal = CoreOutput::default();
        terminal
            .extras
            .get_or_insert_with(Default::default)
            .request_stats = Some(RequestStats(
            [("input_group".into(), json!(42))].into_iter().collect(),
        ));
        state.finish(&mut terminal);
        let last = json_string(&state.frame(terminal, FrameMode::Incremental, "other", None, None));
        let meta = &parse(&last)["meta_info"];
        assert!(meta.get("input_entropy").is_none());
        assert_eq!(last.matches(r#""input_group":"#).count(), 1);
        assert_eq!(meta["input_group"], 42);
        assert!(meta.get("input_vector").is_some());
    }

    /// As Python's `get_time_per_output_token`, a request reports no decode
    /// throughput without a second token or without a positive decode
    /// latency (its first output was also its last).
    #[test]
    fn decode_throughput_needs_two_tokens_and_a_decode_latency() {
        let latency = Some(Duration::from_millis(250));
        assert_eq!(decode_throughput(latency, 3), Some(8.0));
        assert_eq!(decode_throughput(latency, 1), None);
        assert_eq!(decode_throughput(Some(Duration::ZERO), 3), None);
        assert_eq!(decode_throughput(None, 3), None);
    }

    /// The top-logprob keys outside the schema, as Python's TokenizerManager
    /// writes them from the same frame (`testdata/frame_metadata.json`, built
    /// by `prompt_logprob_batch`): byte for byte for each layout a client may
    /// ask for, in place of the nested rows they replace.
    #[test]
    fn top_logprob_keys_match_python_byte_for_byte() {
        use crate::message::request::FlatTopLogprobs;
        let (case, events) = crate::api_server::core::frame_metadata_case("prompt_logprobs");
        let flags = |prompt, output, b64| FlatTopLogprobs {
            prompt,
            output,
            b64,
        };
        let render = |event: usize, flat: FlatTopLogprobs, finished: bool| {
            let mut keys = TopLogprobKeys::new(true, 2, flat).unwrap();
            let mut output = CoreOutput::from(events[event].clone());
            keys.observe(&output);
            let added = keys
                .frame(&mut output, finished)
                .map(|keys| json_string(&keys));
            (added, output.meta_info("rid", None))
        };
        for (event, flat, expected) in [
            (0, flags(false, false, false), "nested"),
            (1, flags(true, false, false), "flat"),
            (1, flags(true, false, true), "b64"),
            (1, flags(true, true, false), "flat_output"),
            (1, flags(true, true, true), "b64_output"),
        ] {
            let (added, meta_info) = render(event, flat, true);
            assert_eq!(
                added.as_deref(),
                case["keys"][expected].as_str(),
                "{expected}"
            );
            let nested_input = if flat.prompt { 0 } else { 3 };
            assert_eq!(
                meta_info.input_top_logprobs.len(),
                nested_input,
                "{expected}"
            );
            let nested_output = if flat.output { 0 } else { 1 };
            assert_eq!(
                meta_info.output_top_logprobs.len(),
                nested_output,
                "{expected}"
            );
        }
        // Before the finished response a flat output table is not written,
        // nor the nested one.
        let (added, meta_info) = render(1, flags(false, true, false), false);
        assert!(!added.unwrap().contains("output_top_logprobs"));
        assert!(meta_info.output_top_logprobs.is_empty());
        // Nothing outside the schema for a request with neither.
        assert_eq!(render(2, flags(false, false, false), true).0, None);
        // Rows of two widths have no flat layout: they stay nested.
        let mut keys = TopLogprobKeys::new(true, 2, flags(true, false, true)).unwrap();
        let mut output = CoreOutput {
            extras: Some(Box::new(crate::message::response::ChunkExtras {
                in_top_val: [-1.0f32, -2.0, -3.0][..].into(),
                in_top_idx: [1, 2, 3][..].into(),
                in_top_lens: vec![0, 2, 1],
                ..Default::default()
            })),
            ..Default::default()
        };
        keys.observe(&output);
        assert!(keys.frame(&mut output, true).is_none());
        assert_eq!(output.meta_info("rid", None).input_top_logprobs.len(), 3);
    }

    /// The flat flags are request-level and read by truthiness, as Python's
    /// `GenerateReqInput` reads them, with its two refusals.
    #[tokio::test]
    async fn flat_top_logprob_flags_follow_generate_req_input() {
        use crate::message::request::FlatTopLogprobs;
        let core = crate::api_server::handlers::CoreHandle::new(
            flume::unbounded().0,
            flume::unbounded().0,
            crate::api_server::handlers::CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Default::default(),
                multimodal: false,
                metadata: crate::api_server::handlers::CoreMetadata::default(),
                metrics: None,
                peer_endpoints: Vec::new(),
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let server_args = crate::message::config::ServerArgs::default();
        let state = AppState {
            core,
            generation_policy: GenerationPolicy::from(&server_args),
            server_args: Arc::new(server_args),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        };
        let (requests, _) = generate_requests(
            &state,
            serde_json::json!({
                "text": ["a", "b"],
                "return_flat_raw_top_logprobs": 1,
                "return_flat_raw_output_top_logprobs": "",
                "return_flat_raw_top_logprobs_b64": true,
            }),
        )
        .unwrap();
        let expected = FlatTopLogprobs {
            prompt: true,
            output: false,
            b64: true,
        };
        assert!(
            requests
                .iter()
                .all(|request| request.flat_top_logprobs == expected)
        );
        for (body, message) in [
            (
                serde_json::json!({"text": "a", "return_flat_raw_top_logprobs_b64": true}),
                "return_flat_raw_top_logprobs_b64 requires return_flat_raw_top_logprobs or \
                 return_flat_raw_output_top_logprobs.",
            ),
            (
                serde_json::json!({
                    "text": "a", "stream": true, "return_flat_raw_output_top_logprobs": true,
                }),
                "return_flat_raw_output_top_logprobs is only set on the finished response and \
                 does not support stream=True.",
            ),
        ] {
            let stream = body["stream"] == true;
            let error = generate_requests(&state, body).unwrap_err();
            assert_eq!(error, (StatusCode::BAD_REQUEST, message.to_owned(), stream));
        }
    }

    /// Timing of a long prompt's top logprobs, decode and render, against the
    /// nested rows every other family still takes (decoded by copy, rendered
    /// one row at a time): `cargo test --release -p sglang-server
    /// prompt_logprob_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing, not a check"]
    fn prompt_logprob_timing() {
        use crate::message::request::FlatTopLogprobs;
        use crate::message::response::{for_each_chunk, frame_decode_batch_cols};
        use rmpv::Value;
        use std::time::Instant;

        const ROWS: usize = 32 * 1024;
        const K: usize = 32;
        let entries = ROWS * K;
        let arr_u = |xs: &[u32]| Value::Array(xs.iter().map(|&x| Value::from(x)).collect());
        let mut poslens = vec![0u32];
        poslens.extend(std::iter::repeat_n(K as u32, ROWS));
        let reqlens = [ROWS as u32 + 1];
        // `input` puts the rows in the prompt family, with weights; else in
        // the output family, as the nested path decodes every family.
        let frame = |input: bool| {
            let mut header = vec![
                Value::Array(vec![Value::from("1")]),
                Value::Array(vec![Value::Nil]),
                arr_u(&[3]),
                arr_u(&[0]),
                arr_u(&[0]),
                arr_u(&[0]),
                arr_u(&[]),
                arr_u(&[]),
            ];
            // out_top, in_top, out_tokids_lp, in_tokids_lp.
            let with_rows = usize::from(input);
            for family in 0..4 {
                let rows = family == with_rows;
                header.push(arr_u(if rows { &reqlens } else { &[] }));
                header.push(arr_u(if rows { &poslens } else { &[] }));
            }
            header.extend([arr_u(&[]), arr_u(&[])]);
            if input {
                for _ in 0..6 {
                    header.push(arr_u(&[]));
                }
                header.extend([
                    Value::Binary(Vec::new()),
                    arr_u(&[]),
                    Value::Nil,
                    arr_u(&[]),
                ]);
                header.push(Value::Array(vec![Value::from(entries as u32)]));
            }
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &Value::Array(header)).unwrap();
            let mut data: Vec<u8> = (0..entries)
                .flat_map(|j| (-(j as f32) * 1e-3 - 0.1).to_le_bytes())
                .collect();
            data.extend((0..entries).flat_map(|j| ((j * 7919 % 200_000) as i32).to_le_bytes()));
            if input {
                data.extend((0..entries).flat_map(|j| (1.0 / (1 + j % K) as f32).to_le_bytes()));
            }
            frame_decode_batch_cols(&bytes, &[&data]).slice(1..)
        };
        let best = |runs: usize, mut run: Box<dyn FnMut() -> usize + '_>| {
            let mut best = f64::MAX;
            let mut len = 0;
            for _ in 0..runs {
                let start = Instant::now();
                len = std::hint::black_box(run());
                best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
            (best, len)
        };
        let decode = |body: &bytes::Bytes| {
            let mut events = Vec::new();
            assert!(for_each_chunk(body, |ev| events.push(ev)).ok);
            CoreOutput::from(events.pop().unwrap())
        };
        let render = |output: &CoreOutput, flat: Option<FlatTopLogprobs>| {
            let mut output = output.clone();
            let logprob_keys = flat.and_then(|flat| {
                let mut keys = TopLogprobKeys::new(true, K as i64, flat)?;
                keys.observe(&output);
                keys.frame(&mut output, true)
            });
            let frame = NativeFrame {
                frame: output.frame("rid", None, None),
                logprob_keys,
                request_stats: None,
                customized_info: ReportedCustomizedInfo::default(),
                keys: None,
            };
            json_string(&frame).len()
        };
        let nested_frame = frame(false);
        let prompt_frame = frame(true);
        let (decode_nested, _) = best(
            5,
            Box::new(|| decode(&nested_frame).completion_tokens as usize),
        );
        let (decode_prompt, _) = best(
            5,
            Box::new(|| decode(&prompt_frame).completion_tokens as usize),
        );
        let nested = decode(&nested_frame);
        let prompt = decode(&prompt_frame);
        let flags = |prompt, b64| FlatTopLogprobs {
            prompt,
            output: false,
            b64,
        };
        let (render_nested, nested_len) = best(5, Box::new(|| render(&nested, None)));
        let (render_weighted, weighted_len) =
            best(5, Box::new(|| render(&prompt, Some(flags(false, false)))));
        let (render_flat, flat_len) =
            best(5, Box::new(|| render(&prompt, Some(flags(true, false)))));
        let (render_b64, b64_len) = best(5, Box::new(|| render(&prompt, Some(flags(true, true)))));
        eprintln!("{ROWS} rows x K={K} ({entries} entries), best of 5:");
        eprintln!("  decode, nested family (copy):            {decode_nested:8.2} ms");
        eprintln!("  decode, prompt family + weights (slices): {decode_prompt:8.2} ms");
        eprintln!(
            "  render nested rows, no weights:          {render_nested:8.2} ms, {nested_len} bytes"
        );
        eprintln!(
            "  render nested rows + nested weights:     {render_weighted:8.2} ms, {weighted_len} bytes"
        );
        eprintln!(
            "  render flat + weights:                   {render_flat:8.2} ms, {flat_len} bytes"
        );
        eprintln!(
            "  render flat b64 + weights:               {render_b64:8.2} ms, {b64_len} bytes"
        );
    }

    /// The serializer writes the generated one's keys, in its order, then a
    /// finished request's stats, then the hook's.
    #[test]
    fn native_frame_keeps_the_schema_keys_first() {
        let schema = api::GenerateResponse {
            text: "ok".into(),
            meta_info: Some(api::GenerateMetaInfo {
                id: "r".into(),
                prompt_tokens: 2,
                ..Default::default()
            }),
            output_ids: Some(api::TokenIds { ids: vec![7] }),
            index: Some(1),
            prompt_token_ids: None,
        };
        let expected = json_string(&schema);
        let empty = NativeFrame {
            frame: schema.clone(),
            logprob_keys: None,
            request_stats: Some(RequestStats::default()),
            customized_info: ReportedCustomizedInfo::default(),
            keys: Some(Box::default()),
        };
        assert_eq!(json_string(&empty), expected);

        let mut keys = GenerateFrameKeys::default();
        keys.meta_info.insert("m".into(), serde_json::json!(1));
        keys.frame.insert("f".into(), serde_json::json!({"k": "v"}));
        let mut stats = serde_json::Map::new();
        stats.insert("num_retractions".into(), serde_json::json!(0));
        stats.insert("queue_time".into(), serde_json::json!(0.5));
        let added = NativeFrame {
            frame: schema,
            logprob_keys: None,
            request_stats: Some(RequestStats(stats)),
            customized_info: ReportedCustomizedInfo::default(),
            keys: Some(Box::new(keys)),
        };
        let mut with_meta: serde_json::Value = parse(&expected);
        with_meta["meta_info"]["num_retractions"] = serde_json::json!(0);
        with_meta["meta_info"]["queue_time"] = serde_json::json!(0.5);
        with_meta["meta_info"]["m"] = serde_json::json!(1);
        with_meta["f"] = serde_json::json!({"k": "v"});
        assert_eq!(json_string(&added), with_meta.to_string());
    }

    /// A recording hook's annotator: every frame it was handed (without its
    /// `customized_info`), in order, each frame marked with its position as
    /// `meta_info.hook_frame`.
    #[derive(Clone, Debug, Default)]
    struct Recorded(Arc<std::sync::Mutex<Vec<GenerateFrameInfo<'static>>>>);

    impl Recorded {
        fn hook(&self) -> Option<RequestHook> {
            Some(RequestHook {
                hook: Arc::new(self.clone()),
                frames: Box::new(self.clone()),
            })
        }

        fn frames(&self) -> Vec<GenerateFrameInfo<'static>> {
            self.0.lock().unwrap().clone()
        }
    }

    impl crate::GenerateHook for Recorded {
        fn start(
            &self,
            _: &GenerateRequest,
            _: &HeaderMap,
            _: Option<&serde_json::Map<String, serde_json::Value>>,
        ) -> Box<dyn GenerateFrameHook> {
            Box::new(self.clone())
        }
    }

    impl GenerateFrameHook for Recorded {
        fn annotate(&mut self, frame: &GenerateFrameInfo<'_>, keys: &mut GenerateFrameKeys) {
            let mut frames = self.0.lock().unwrap();
            keys.meta_info
                .insert("hook_frame".into(), serde_json::json!(frames.len()));
            frames.push(GenerateFrameInfo {
                finished: frame.finished,
                decode_latency: frame.decode_latency,
                customized_info: &[],
            });
        }
    }

    /// A cumulative stream calls the hook once per frame it emits, in order:
    /// each intermediate frame (one for a coalesced backlog) unfinished and
    /// without a decode latency, then the terminal one with this frontend's
    /// decode latency (a streamed request carries no scheduler measure). Each
    /// frame carries its own call's keys beside its cumulative text.
    #[tokio::test]
    async fn generate_hook_annotates_intermediate_cumulative_frames() {
        let recorded = Recorded::default();
        let (tx, rx) = mpsc::channel(8);
        let (call, mut request) = timed_call(10, rx);
        request.hook = recorded.hook();
        let stream = generation_event_stream(vec![(call, request)], false, false);
        futures::pin_mut!(stream);

        tx.send(frame(10, "a")).await.unwrap();
        let first = parse(&stream.next().await.unwrap());
        tx.send(frame(10, "b")).await.unwrap();
        tx.send(frame(10, "c")).await.unwrap();
        let backlog = parse(&stream.next().await.unwrap());
        tx.send(done(10, "!")).await.unwrap();
        let terminal = parse(&stream.next().await.unwrap());
        assert_eq!(stream.next().await.unwrap(), "[DONE]");

        for (position, (frame, text)) in [(&first, "a"), (&backlog, "abc"), (&terminal, "abc!")]
            .into_iter()
            .enumerate()
        {
            assert_eq!(frame["text"], text);
            assert_eq!(frame["meta_info"]["hook_frame"], position, "{text}");
        }
        let frames = recorded.frames();
        let finished: Vec<bool> = frames.iter().map(|frame| frame.finished).collect();
        assert_eq!(finished, [false, false, true]);
        assert!(
            frames[..2]
                .iter()
                .all(|frame| frame.decode_latency.is_none())
        );
        let decode_latency = frames[2].decode_latency.expect("terminal").as_secs_f64();
        let e2e_latency = terminal["meta_info"]["e2e_latency"].as_f64().unwrap();
        assert!(
            decode_latency <= e2e_latency,
            "{decode_latency} > {e2e_latency}"
        );
    }

    /// The scheduler's decode latency, as Python's `push_generation` frames it
    /// (`testdata/frame_metadata.json`), reaches the hook on a unary request's
    /// terminal frame, also from behind logprob columns, in place of this
    /// frontend's own measure (zero here: the terminal is the first output).
    #[tokio::test]
    async fn scheduler_decode_latency_reaches_the_hook() {
        for (name, rid) in [("batch", "done"), ("logprob_batch", "logprobs")] {
            let (case, events) = crate::api_server::core::frame_metadata_case(name);
            let mut event = events
                .into_iter()
                .find(|event| event.rid.as_str() == rid)
                .unwrap();
            event.rid = Rid::from("10".to_owned());
            let expected = case["decode_latencies"][rid]
                .as_f64()
                .map(Duration::from_secs_f64);
            assert!(expected.is_some(), "{name}: the fixture times {rid}");

            let recorded = Recorded::default();
            let (tx, rx) = mpsc::channel(1);
            let (mut call, mut request) = timed_call(10, rx);
            request.hook = recorded.hook();
            tx.send(ResponseItem::Done(event)).await.unwrap();
            let (status, item) = drain_unary(&mut call, "client-rid", request).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(
                serde_json::to_value(&item).unwrap()["meta_info"]["hook_frame"],
                0
            );

            let frames = recorded.frames();
            assert_eq!(frames.len(), 1, "{name}");
            assert!(frames[0].finished, "{name}");
            assert_eq!(frames[0].decode_latency, expected, "{name}");
        }
    }

    /// The native unary response uses the same names and meanings as Python's
    /// TokenizerManager metadata, and adds e2e_latency only on the terminal
    /// result. The timer is seconds from normalized-request acceptance through
    /// terminal-output handling.
    #[tokio::test]
    async fn unary_terminal_meta_info_matches_python_semantics() {
        let (tx, rx) = mpsc::channel(2);
        tx.send(ResponseItem::Done(ChunkEvent {
            rid: "internal-rid".into(),
            text: "ok".into(),
            token_ids: vec![7, 8],
            prompt_tokens: 5,
            completion_tokens: 2,
            finish_reason: serde_json::from_value(serde_json::json!({
                "type": "length",
                "length": 2
            }))
            .expect("finish reason must parse"),
            ..Default::default()
        }))
        .await
        .unwrap();
        let mut call =
            CoreCall::from_test_generation_parts("internal-rid".into(), rx, flume::unbounded().0);

        let timing = RequestTiming {
            created_at: Instant::now() - Duration::from_millis(20),
            time_to_first_token: None,
            e2e_latency: None,
        };
        let request = RequestState {
            timing,
            scheduler_decode_latency: None,
            report_decode_throughput: false,
            output_token_logprobs: 0,
            customized_info: CustomizedInfoState::default(),
            hook: None,
            top_logprobs: None,
        };
        let (status, item) = drain_unary(&mut call, "client-rid", request).await;
        let value = serde_json::to_value(&item).unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["meta_info"]["id"], "client-rid");
        assert_eq!(value["meta_info"]["prompt_tokens"], 5);
        assert_eq!(value["meta_info"]["completion_tokens"], 2);
        assert_eq!(
            value["meta_info"]["finish_reason"],
            serde_json::json!({"type": "length", "length": 2, "ignored_stop": null})
        );
        assert!(
            value["meta_info"]["e2e_latency"].as_f64().unwrap() >= 0.020,
            "latency is expressed in seconds from request creation"
        );
        assert!(
            value["meta_info"].get("ttft").is_none()
                && value["meta_info"].get("time_to_first_token").is_none(),
            "TTFT is recorded internally but is not part of this PR's API"
        );
    }

    /// Two sub-requests' frames interleave into one stream, each tagged with its
    /// batch `index`; text accumulates per item; `[DONE]` comes only after both
    /// terminate, then the stream ends.
    #[tokio::test]
    async fn interleaves_indexes_and_accumulates() {
        let (tx0, rx0) = mpsc::channel(8);
        let (tx1, rx1) = mpsc::channel(8);
        let calls = vec![timed_call(10, rx0), timed_call(11, rx1)];
        let stream = generation_event_stream(calls, false, true);
        futures::pin_mut!(stream);

        // Drive deterministically: exactly one channel has data before each poll.
        tx0.send(frame(10, "a")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["index"], 0);
        assert_eq!(v["text"], "a");

        tx1.send(frame(11, "b")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["index"], 1);
        assert_eq!(v["text"], "b");

        tx0.send(done(10, "!")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["index"], 0);
        assert_eq!(v["text"], "a!", "cumulative per item");
        assert_eq!(v["meta_info"]["finish_reason"]["type"], "length");
        assert!(v["meta_info"]["e2e_latency"].as_f64().unwrap() >= 0.010);

        tx1.send(done(11, "?")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["index"], 1);
        assert_eq!(v["text"], "b?");
        assert!(v["meta_info"]["e2e_latency"].as_f64().unwrap() >= 0.010);

        assert_eq!(stream.next().await.unwrap(), "[DONE]");
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn dropping_stream_aborts_only_unfinished_calls() {
        use crate::tokenizer_manager::wiring::AbortSource;

        let (tx0, rx0) = mpsc::channel(8);
        let (tx1, rx1) = mpsc::channel(8);
        let (abort_tx, abort_rx) = flume::unbounded();
        let calls = vec![
            timed_call_with_abort(10, rx0, abort_tx.clone()),
            timed_call_with_abort(11, rx1, abort_tx),
        ];
        let mut stream = Box::pin(generation_event_stream(calls, false, true));

        tx0.send(done(10, "done")).await.unwrap();
        assert_eq!(parse(&stream.next().await.unwrap())["index"], 0);
        tx1.send(frame(11, "live")).await.unwrap();
        assert_eq!(parse(&stream.next().await.unwrap())["index"], 1);

        drop(stream);
        assert!(matches!(
            abort_rx.recv().unwrap(),
            AbortSource::Guard(rid) if rid.as_str() == "11"
        ));
        assert!(abort_rx.try_recv().is_err());
    }

    /// A core failure before the stream starts is one SSE frame with Python's
    /// `type` and `retryable` for its kind; unary, it's the bare native body.
    #[tokio::test]
    async fn core_error_frames_name_type_and_retryable() {
        for (error, code, error_type, retryable) in [
            (CoreError::Unavailable, 503, "invalid_request_error", false),
            (
                CoreError::Internal("bug".into()),
                500,
                "internal_error",
                true,
            ),
        ] {
            let message = error.to_string();
            let streamed = native_core_error(error.clone(), true);
            assert_eq!(streamed.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(streamed.into_body(), 64 * 1024)
                .await
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            let frame = text
                .strip_prefix("data: ")
                .and_then(|rest| rest.strip_suffix("\n\ndata: [DONE]\n\n"))
                .unwrap_or_else(|| panic!("one error frame then [DONE]: {text}"));
            assert_eq!(
                parse(frame),
                serde_json::json!({"error": {
                    "message": message, "code": code, "type": error_type, "retryable": retryable,
                }})
            );

            let unary = native_core_error(error, false);
            assert_eq!(unary.status().as_u16(), code);
            let bytes = axum::body::to_bytes(unary.into_body(), 64 * 1024)
                .await
                .unwrap();
            assert_eq!(
                parse(std::str::from_utf8(&bytes).unwrap()),
                serde_json::json!({"error": {"message": message, "code": code}})
            );
        }
    }

    /// The Rust server answers the failures Python's handler answered in
    /// `testdata/error_frames.json` (built by `build_rust_error_frames_fixture`
    /// in `test_rust_server_error_frames.py`): the same stream frame, and the
    /// same unary status and body, which Rust extends with `code` only.
    #[tokio::test]
    async fn error_frames_match_python_fixture() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/error_frames.json")).unwrap();
        for (name, case) in fixture.as_object().unwrap() {
            let message = case["message"].as_str().unwrap().to_owned();
            let error = match name.as_str() {
                "invalid_argument" => CoreError::InvalidArgument(message),
                "status_503" => CoreError::Overloaded(message),
                other => panic!("no Rust failure for fixture case {other}"),
            };

            let streamed = native_core_error(error.clone(), true);
            assert_eq!(
                streamed.status().as_u16(),
                case["stream"]["status"],
                "{name}"
            );
            let bytes = axum::body::to_bytes(streamed.into_body(), 64 * 1024)
                .await
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            let frame = text
                .strip_prefix("data: ")
                .and_then(|rest| rest.strip_suffix("\n\ndata: [DONE]\n\n"))
                .unwrap_or_else(|| panic!("one error frame then [DONE]: {text}"));
            assert_eq!(parse(frame), case["stream"]["frame"], "{name}");

            let unary = native_core_error(error, false);
            assert_eq!(unary.status().as_u16(), case["unary"]["status"], "{name}");
            let bytes = axum::body::to_bytes(unary.into_body(), 64 * 1024)
                .await
                .unwrap();
            let mut body = parse(std::str::from_utf8(&bytes).unwrap());
            assert_eq!(body["error"]["code"], case["unary"]["status"], "{name}");
            body["error"].as_object_mut().unwrap().remove("code");
            assert_eq!(body, case["unary"]["body"], "{name}");
        }
    }

    /// A per-item error is surfaced with its `index` and doesn't end the batch;
    /// `[DONE]` still waits for the other item.
    #[tokio::test]
    async fn per_item_error_carries_index() {
        let (tx0, rx0) = mpsc::channel(8);
        let (tx1, rx1) = mpsc::channel(8);
        let log = Arc::default();
        let calls: Vec<_> = [timed_call(10, rx0), timed_call(11, rx1)]
            .into_iter()
            .map(|(call, mut request)| {
                request.hook = Some(RequestHook {
                    hook: Arc::new(TopPHook::default()),
                    frames: TopPFrames::logging(&log),
                });
                (call, request)
            })
            .collect();
        let stream = generation_event_stream(calls, false, true);
        futures::pin_mut!(stream);

        tx0.send(ResponseItem::Error(Error::Validation("bad".into())))
            .await
            .unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["index"], 0);
        assert_eq!(v["error"]["code"], 400);
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["retryable"], false);

        tx1.send(done(11, "ok")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["index"], 1);

        assert_eq!(stream.next().await.unwrap(), "[DONE]");
        // A package's hook hears of the failure, and of the other item's end.
        let log = log.lock().unwrap();
        assert_eq!(log[0]["failed"], serde_json::json!([400, "bad"]));
        assert_eq!(log[1]["completion_tokens"], 1);
    }

    /// A scheduler abort that carried an error status ends a stream on a
    /// normal frame, as Python's server ends it: the output so far, the
    /// request's counts, and the abort as the finish reason, then `[DONE]`.
    /// A unary response answers with the abort's status and message instead.
    #[tokio::test]
    async fn scheduler_abort_ends_a_stream_on_a_frame_and_fails_unary() {
        let finish_reason = serde_json::json!({
            "type": "abort",
            "message": "media decode failed",
            "status_code": 432,
            "err_type": "BadRequestError"
        });
        let abort = |rid: u64| {
            ResponseItem::Done(ChunkEvent {
                rid: Rid::from(rid.to_string()),
                prompt_tokens: 5,
                finish_reason: serde_json::from_value(finish_reason.clone()).unwrap(),
                ..Default::default()
            })
        };

        let (tx, rx) = mpsc::channel(8);
        let stream = generation_event_stream(vec![timed_call(10, rx)], false, false);
        futures::pin_mut!(stream);
        tx.send(frame(10, "partial")).await.unwrap();
        assert_eq!(parse(&stream.next().await.unwrap())["text"], "partial");
        tx.send(abort(10)).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert!(v.get("error").is_none(), "no error item: {v}");
        assert_eq!(v["text"], "partial");
        assert_eq!(v["meta_info"]["prompt_tokens"], 5);
        assert_eq!(v["meta_info"]["completion_tokens"], 1);
        assert_eq!(v["meta_info"]["finish_reason"], finish_reason);
        assert!(v["meta_info"]["e2e_latency"].as_f64().unwrap() >= 0.010);
        assert_eq!(stream.next().await.unwrap(), "[DONE]");

        let (tx, rx) = mpsc::channel(8);
        tx.send(abort(11)).await.unwrap();
        let (mut call, timing) = timed_call(11, rx);
        let (status, item) = drain_unary(&mut call, "11", timing).await;
        assert_eq!(status.as_u16(), 432);
        let v = serde_json::to_value(&item).unwrap();
        assert_eq!(v["error"]["code"], 432);
        assert_eq!(v["error"]["message"], "media decode failed");
    }

    /// An abort's other keys follow its own in `meta_info.finish_reason` and
    /// in a unary error object (where the native keys win), whose response
    /// carries the abort as a
    /// [`RejectedAbort`]; an abort with an `error_frame` ends a native stream
    /// on that object, with the abort's message, once the hook saw the
    /// request finish, and never shows it in `finish_reason`.
    #[tokio::test]
    async fn abort_extras_reach_the_client_and_an_error_frame_ends_the_stream() {
        let abort = |rid: u64, error_frame: bool| {
            let mut reason = serde_json::json!({
                "type": "abort",
                "message": "backend lost",
                "status_code": 503,
                "err_type": "media",
                "origin": "backend-1",
                "code": 200,
            });
            if error_frame {
                reason["error_frame"] = serde_json::json!({"message": "unsanitized", "type": "media_error", "code": 503});
            }
            ResponseItem::Done(ChunkEvent {
                rid: Rid::from(rid.to_string()),
                finish_reason: serde_json::from_value(reason).unwrap(),
                ..Default::default()
            })
        };
        let echoed = serde_json::json!({
            "type": "abort",
            "message": "backend lost",
            "status_code": 503,
            "err_type": "media",
            "origin": "backend-1",
            "code": 200,
        });

        let (tx, rx) = mpsc::channel(8);
        let stream = generation_event_stream(vec![timed_call(10, rx)], false, false);
        futures::pin_mut!(stream);
        tx.send(abort(10, false)).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["meta_info"]["finish_reason"], echoed);
        assert_eq!(stream.next().await.unwrap(), "[DONE]");

        let (tx, rx) = mpsc::channel(8);
        let log = Arc::default();
        let (call, mut request) = timed_call(11, rx);
        request.hook = Some(RequestHook {
            hook: Arc::new(TopPHook::default()),
            frames: TopPFrames::logging(&log),
        });
        let stream = generation_event_stream(vec![(call, request)], false, false);
        futures::pin_mut!(stream);
        tx.send(abort(11, true)).await.unwrap();
        assert_eq!(
            parse(&stream.next().await.unwrap()),
            serde_json::json!({"error": {"message": "backend lost", "type": "media_error", "code": 503}})
        );
        assert_eq!(stream.next().await.unwrap(), "[DONE]");
        assert_eq!(
            log.lock().unwrap().len(),
            1,
            "the hook saw the request finish"
        );

        // Without a message of its own, the abort's frame never shows the
        // one its `error_frame` carries.
        let (tx, rx) = mpsc::channel(8);
        let stream = generation_event_stream(vec![timed_call(13, rx)], false, false);
        futures::pin_mut!(stream);
        let reason = serde_json::json!({
            "type": "abort",
            "status_code": 503,
            "error_frame": {"message": "rid 13#00ff00ff00ff00ff"},
        });
        tx.send(ResponseItem::Done(ChunkEvent {
            rid: Rid::from("13".to_owned()),
            finish_reason: serde_json::from_value(reason).unwrap(),
            ..Default::default()
        }))
        .await
        .unwrap();
        assert_eq!(
            parse(&stream.next().await.unwrap()),
            serde_json::json!({"error": {"message": "request aborted"}})
        );

        let (tx, rx) = mpsc::channel(8);
        tx.send(abort(12, true)).await.unwrap();
        let (mut call, timing) = timed_call(12, rx);
        let error = drain_unary_frame(&mut call, "12", timing)
            .await
            .unwrap_err();
        let response = unary_error_response(error);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let rejected = response
            .extensions()
            .get::<RejectedAbort>()
            .unwrap()
            .clone();
        assert_eq!(
            (rejected.err_type.as_deref(), rejected.message.as_str()),
            (Some("media"), "backend lost")
        );
        assert_eq!(
            serde_json::Value::from(rejected.extra),
            serde_json::json!({"origin": "backend-1", "code": 200})
        );
        let bytes = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        assert_eq!(
            parse(std::str::from_utf8(&bytes).unwrap()),
            serde_json::json!({"error": {"message": "backend lost", "code": 503, "origin": "backend-1"}})
        );
    }

    /// A processor's media failure answers as a scheduler abort does: its
    /// status, its other keys after the native ones in a unary body, which
    /// carries it as a [`RejectedAbort`], and its `error_frame`, where it
    /// sets one, as a stream's frame.
    #[tokio::test]
    async fn media_failures_answer_as_aborts() {
        let abort = |error_frame: bool| {
            Arc::new(AbortReason {
                message: Some("busy".into()),
                status_code: Some(429),
                err_type: Some("media".into()),
                error_frame: error_frame.then(|| {
                    serde_json::json!({"message": "unsanitized", "type": "media_busy"})
                        .as_object()
                        .unwrap()
                        .clone()
                }),
                extra: serde_json::json!({"origin": "backend-1", "code": 200})
                    .as_object()
                    .unwrap()
                    .clone(),
            })
        };
        for error_frame in [true, false] {
            let unary = native_core_error(CoreError::Rejected(abort(error_frame)), false);
            assert_eq!(unary.status(), StatusCode::TOO_MANY_REQUESTS);
            let rejected = unary.extensions().get::<RejectedAbort>().unwrap().clone();
            assert_eq!(rejected.status, StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(
                (rejected.err_type.as_deref(), rejected.message.as_str()),
                (Some("media"), "busy")
            );
            assert_eq!(
                serde_json::Value::from(rejected.extra),
                serde_json::json!({"origin": "backend-1", "code": 200})
            );
            let bytes = axum::body::to_bytes(unary.into_body(), 64 * 1024)
                .await
                .unwrap();
            assert_eq!(
                parse(std::str::from_utf8(&bytes).unwrap()),
                serde_json::json!({"error": {"message": "busy", "code": 429, "origin": "backend-1"}})
            );

            let (tx, rx) = mpsc::channel(8);
            tx.send(ResponseItem::Error(Error::Encode(
                crate::MediaError::Status(abort(error_frame)),
            )))
            .await
            .unwrap();
            let stream = generation_event_stream(vec![timed_call(13, rx)], false, true);
            futures::pin_mut!(stream);
            let expected = match error_frame {
                true => serde_json::json!({
                    "error": {"message": "busy", "type": "media_busy"}, "index": 0,
                }),
                false => serde_json::json!({"error": {
                    "message": "busy", "code": 429, "type": "invalid_request_error", "retryable": false,
                }, "index": 0}),
            };
            assert_eq!(parse(&stream.next().await.unwrap()), expected);
            assert_eq!(stream.next().await.unwrap(), "[DONE]");

            let streamed = native_core_error(CoreError::Rejected(abort(error_frame)), true);
            let bytes = axum::body::to_bytes(streamed.into_body(), 64 * 1024)
                .await
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            let frame = text
                .strip_prefix("data: ")
                .and_then(|rest| rest.strip_suffix("\n\ndata: [DONE]\n\n"))
                .unwrap_or_else(|| panic!("one error frame then [DONE]: {text}"));
            let mut expected = expected;
            expected.as_object_mut().unwrap().remove("index");
            assert_eq!(parse(frame), expected);
        }
    }

    /// A request that ends with no output tokens (a `max_new_tokens: 0`
    /// scoring read, or a scheduler abort before the first token) still
    /// carries `output_ids`, empty, on every frame shape, as Python's output
    /// dict does: the unary body, a cumulative and an incremental stream's
    /// terminal frame, and a batch item's frame.
    #[tokio::test]
    async fn zero_token_finish_keeps_empty_output_ids() {
        let zero = |rid: u64, finish_reason: serde_json::Value| {
            ResponseItem::Done(ChunkEvent {
                rid: Rid::from(rid.to_string()),
                prompt_tokens: 5,
                finish_reason: serde_json::from_value(finish_reason).unwrap(),
                ..Default::default()
            })
        };
        let length_zero = serde_json::json!({"type": "length", "length": 0});

        let (tx, rx) = mpsc::channel(8);
        tx.send(zero(20, length_zero.clone())).await.unwrap();
        let (mut call, timing) = timed_call(20, rx);
        let (status, item) = drain_unary(&mut call, "20", timing).await;
        assert_eq!(status, StatusCode::OK);
        let v = serde_json::to_value(&item).unwrap();
        assert_eq!(v["output_ids"], serde_json::json!([]));
        assert_eq!(v["meta_info"]["completion_tokens"], 0);
        assert_eq!(v["meta_info"]["finish_reason"]["length"], 0);

        for (incremental, with_index) in [(false, false), (true, false), (false, true)] {
            let (tx, rx) = mpsc::channel(8);
            let stream = generation_event_stream(vec![timed_call(21, rx)], incremental, with_index);
            futures::pin_mut!(stream);
            tx.send(zero(21, length_zero.clone())).await.unwrap();
            let v = parse(&stream.next().await.unwrap());
            assert_eq!(
                v["output_ids"],
                serde_json::json!([]),
                "{incremental} {with_index}"
            );
            assert_eq!(v["meta_info"]["finish_reason"]["length"], 0);
            assert_eq!(stream.next().await.unwrap(), "[DONE]");
        }

        // An abort before any token ends the stream on a frame with no ids.
        let abort = serde_json::json!({
            "type": "abort",
            "message": "aborted before the first token",
            "status_code": 503,
            "err_type": "ServiceUnavailable"
        });
        let (tx, rx) = mpsc::channel(8);
        let stream = generation_event_stream(vec![timed_call(22, rx)], false, false);
        futures::pin_mut!(stream);
        tx.send(zero(22, abort.clone())).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["output_ids"], serde_json::json!([]));
        assert_eq!(v["meta_info"]["finish_reason"], abort);
        assert_eq!(stream.next().await.unwrap(), "[DONE]");
    }

    /// `incremental=true`: each frame carries this step's **delta** text/output_ids,
    /// but `meta_info.completion_tokens` stays cumulative (matching Python), and
    /// so does the cached-token split, which a scheduler abort does not carry.
    #[tokio::test]
    async fn incremental_emits_deltas_with_cumulative_count() {
        use crate::message::response::{CachedTokensDetails, ChunkExtras};

        let (tx, rx) = mpsc::channel(8);
        let calls = vec![timed_call(10, rx)];
        let stream = generation_event_stream(calls, true, true);
        futures::pin_mut!(stream);
        let with_extras = |item: ResponseItem, extras: ChunkExtras| {
            let (ResponseItem::Frame(mut chunk) | ResponseItem::Done(mut chunk)) = item else {
                unreachable!()
            };
            chunk.cached_tokens = 3;
            chunk.extras = Some(Box::new(extras));
            chunk
        };
        let split = serde_json::json!({"device": 1, "host": 2});

        let hello = with_extras(
            frame(10, "Hello"),
            ChunkExtras {
                cached_tokens_details: Some(CachedTokensDetails {
                    device: 1,
                    host: 2,
                    storage: None,
                    storage_backend: None,
                }),
                ..Default::default()
            },
        );
        tx.send(ResponseItem::Frame(hello)).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["text"], "Hello");
        assert_eq!(v["meta_info"]["completion_tokens"], 1);
        assert_eq!(v["meta_info"]["cached_tokens_details"], split);
        assert!(v["meta_info"].get("e2e_latency").is_none());

        tx.send(frame(10, " world")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["text"], " world", "delta, not cumulative 'Hello world'");
        assert_eq!(
            v["meta_info"]["completion_tokens"], 2,
            "count stays cumulative"
        );
        assert!(v["meta_info"].get("e2e_latency").is_none());

        let aborted = with_extras(
            done(10, "!"),
            ChunkExtras {
                abort_output: true,
                ..Default::default()
            },
        );
        tx.send(ResponseItem::Done(aborted)).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["text"], "!");
        assert_eq!(v["meta_info"]["completion_tokens"], 3);
        assert_eq!(v["meta_info"]["finish_reason"]["type"], "length");
        assert_eq!(v["meta_info"]["cached_tokens_details"], split);
        assert!(v["meta_info"]["e2e_latency"].as_f64().unwrap() >= 0.010);

        assert_eq!(stream.next().await.unwrap(), "[DONE]");
    }

    /// The single-request shape (`with_index=false`, one receiver) omits the
    /// `index` field entirely, and still terminates with `[DONE]`.
    #[tokio::test]
    async fn single_shape_omits_index() {
        let (tx, rx) = mpsc::channel(8);
        let calls = vec![timed_call(10, rx)];
        let stream = generation_event_stream(calls, false, false);
        futures::pin_mut!(stream);

        tx.send(done(10, "hi")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["text"], "hi");
        assert!(v.get("index").is_none(), "single response has no index");
        assert!(v["meta_info"]["e2e_latency"].as_f64().unwrap() >= 0.010);

        assert_eq!(stream.next().await.unwrap(), "[DONE]");
    }

    /// A backlog of cumulative chunks collapses to a single frame carrying the latest
    /// state — each cumulative frame supersedes the last, so emitting the intermediate
    /// ones ships the full O(T) payload again for nothing. Mirrors the Python waiter's
    /// `out = out_list[-1]`. This is the whole point of draining in `recv_indexed`.
    #[tokio::test]
    async fn cumulative_backlog_coalesces_to_latest() {
        let (tx, rx) = mpsc::channel(8);
        let calls = vec![timed_call(10, rx)];
        let stream = generation_event_stream(calls, false, false);
        futures::pin_mut!(stream);

        // Three chunks queued before the stream is ever polled (a client falling behind).
        tx.send(frame(10, "a")).await.unwrap();
        tx.send(frame(10, "b")).await.unwrap();
        tx.send(frame(10, "c")).await.unwrap();

        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["text"], "abc", "one frame, full cumulative text");
        assert_eq!(v["meta_info"]["completion_tokens"], 3, "no tokens lost");

        // The terminal frame still carries everything, and only then does [DONE] land.
        tx.send(done(10, "!")).await.unwrap();
        let v = parse(&stream.next().await.unwrap());
        assert_eq!(v["text"], "abc!");
        assert_eq!(v["meta_info"]["finish_reason"]["type"], "length");
        assert_eq!(stream.next().await.unwrap(), "[DONE]");
    }

    /// A runtime close must not overtake output that was already queued. The
    /// cumulative adapter first exposes the produced text, then reports the
    /// truncation on the next event, preserving the Step 2 HTTP behavior.
    #[tokio::test]
    async fn cumulative_output_precedes_truncation_error() {
        let (tx, rx) = mpsc::channel(8);
        let calls = vec![timed_call(10, rx)];
        let stream = generation_event_stream(calls, false, false);
        futures::pin_mut!(stream);

        tx.send(frame(10, "already-produced")).await.unwrap();
        drop(tx);

        let output = parse(&stream.next().await.unwrap());
        assert_eq!(output["text"], "already-produced");

        let failure = parse(&stream.next().await.unwrap());
        assert_eq!(failure["error"]["code"], 500);
        assert_eq!(
            failure["error"]["message"],
            "response truncated before completion"
        );
        assert_eq!(stream.next().await.unwrap(), "[DONE]");
        assert!(stream.next().await.is_none());
    }

    /// Incremental frames are *deltas*, so a backlog must emit every one — dropping
    /// any would silently lose tokens. Only the cumulative protocol may coalesce.
    #[tokio::test]
    async fn incremental_backlog_emits_every_delta() {
        let (tx, rx) = mpsc::channel(8);
        let calls = vec![timed_call(10, rx)];
        let stream = generation_event_stream(calls, true, false);
        futures::pin_mut!(stream);

        tx.send(frame(10, "a")).await.unwrap();
        tx.send(frame(10, "b")).await.unwrap();
        tx.send(frame(10, "c")).await.unwrap();

        for (n, expect) in [(1, "a"), (2, "b"), (3, "c")] {
            let v = parse(&stream.next().await.unwrap());
            assert_eq!(v["text"], expect, "delta {n} must not be dropped");
            assert_eq!(
                v["meta_info"]["completion_tokens"], n,
                "count stays cumulative"
            );
        }
    }

    /// `json_bytes` and the parse `decode_body` makes of them accept and
    /// reject exactly what `Json<Value>` does, with the same rejection text,
    /// and keep the bytes as sent.
    #[tokio::test]
    async fn json_bytes_and_their_parse_match_the_json_extractor() {
        use axum::extract::FromRequest;

        let request = |content_type: Option<&str>, body: &'static str| {
            let mut builder = http::Request::builder().method("POST").uri("/generate");
            if let Some(content_type) = content_type {
                builder = builder.header(http::header::CONTENT_TYPE, content_type);
            }
            builder.body(axum::body::Body::from(body)).unwrap()
        };
        let body = "{ \"text\": \"hi\",  \"rid\": \"r\" }";
        for (content_type, body) in [
            (Some("application/json"), body),
            (Some("application/json; charset=utf-8"), body),
            (Some("application/vnd.api+json"), body),
            (Some("text/plain"), body),
            (None, body),
            (Some("application/json"), "{\"text\": "),
            (Some("application/json"), "[1, 2"),
        ] {
            let ours = json_bytes(&(), request(content_type, body))
                .await
                .and_then(|raw| {
                    Json::<serde_json::Value>::from_bytes(&raw).map(|Json(value)| (value, raw))
                });
            let axums =
                Json::<serde_json::Value>::from_request(request(content_type, body), &()).await;
            match (ours, axums) {
                (Ok((value, raw)), Ok(Json(expected))) => {
                    assert_eq!(value, expected);
                    assert_eq!(raw, body.as_bytes(), "the bytes as sent");
                }
                (Err(ours), Err(axums)) => {
                    assert_eq!(ours.status(), axums.status(), "{content_type:?} {body}");
                    assert_eq!(ours.body_text(), axums.body_text());
                }
                (ours, axums) => panic!(
                    "{content_type:?} {body}: ours ok={}, axum ok={}",
                    ours.is_ok(),
                    axums.is_ok()
                ),
            }
        }
    }

    /// Python takes `PUT /generate` as well as POST, with the same handler:
    /// a malformed body is the same 400 on both verbs.
    #[tokio::test]
    async fn generate_takes_put_like_post() {
        use crate::api_server::handlers::{CoreConfig, CoreHandle, CoreMetadata};
        let (intake_tx, _intake_rx) = flume::unbounded();
        let (abort_tx, _abort_rx) = flume::unbounded();
        let core = CoreHandle::new(
            intake_tx,
            abort_tx,
            CoreConfig {
                response_capacity: 8,
                response_activity: Default::default(),
                thread_panics: Default::default(),
                startup_ready: true,
                is_disaggregation: false,
                mm_limits: Vec::new(),
                multimodal: false,
                metrics: None,
                peer_endpoints: Vec::new(),
                metadata: CoreMetadata::default(),
                request_log: None,
                generate_validator: None,
                abort_hook: None,
            },
        );
        let state = Arc::new(AppState {
            core,
            server_args: Arc::new(crate::message::config::ServerArgs::default()),
            generation_policy: GenerationPolicy::default(),
            chat_formatter: None,
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        });
        for method in ["POST", "PUT"] {
            let request = Request::builder()
                .method(method)
                .uri("/generate")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"text": 5}"#))
                .unwrap();
            let response = routes()
                .with_state(state.clone())
                .oneshot(request)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{method}");
        }
    }
}
