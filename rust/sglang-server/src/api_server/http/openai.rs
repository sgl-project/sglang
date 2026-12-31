//! OpenAI-compatible generation endpoints.
//!
//! The HTTP adapter stays deliberately thin: Dynamo owns the standard OpenAI
//! request and response primitives. [`CoreOutput`] remains the one backend
//! output type for both unary and streaming responses.

use axum::{
    Json, Router,
    body::Bytes,
    extract::{FromRequest, Request, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    response::Response,
};
use futures::StreamExt;
use sglang_processor::ChatFormatterOptions;
use sglang_processor::openai::OPENAI_MAX_N;
use std::sync::Arc;

pub(crate) mod chat;
#[cfg(test)]
mod chat_input_tests;
mod completions;
#[cfg(test)]
#[path = "../../../../sglang-processor/tests/fixtures/host_parity.rs"]
mod host_parity;
mod lowered;
mod models;
pub(crate) mod pd_routing;
pub(crate) mod score;
mod template;
mod tokenize;
pub(crate) mod tools;

pub(super) use lowered::OpenAiChat;
pub(crate) use template::{ChatFormatter, ChatTemplateKwargs};

use super::app::AppState;
use crate::api_server::core::{CoreError, CoreEvent, CoreOutput, ReceivedAs};
use crate::api_server::handlers::CoreCall;
use crate::message::config::ServerArgs;
use crate::message::request::GenerateRequest;
use crate::utils::response::error_response;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;

use crate::message::request::RenderedChat;

const MAX_OPENAI_CHOICES: usize = 4096;

/// The routes this module owns, mounted by `api_server::serve`.
pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .merge(models::routes())
        .merge(completions::routes())
        .merge(chat::routes())
        .merge(score::routes())
        .merge(tokenize::routes())
}

/// Render `request`'s messages with the served chat template, for the other
/// chat-shaped frontends (Ollama) that share the OpenAI adapter's formatter.
pub(crate) fn render_chat_prompt(
    formatter: &ChatFormatter,
    request: &CreateChatCompletionRequest,
    defaults: &ChatTemplateKwargs,
) -> Result<RenderedChat, String> {
    let body = serde_json::to_value(request).map_err(|error| error.to_string())?;
    template::render_chat(formatter, &body, request, defaults).map_err(|error| error.to_string())
}

/// Resolve the formatter for OpenAI chat completions. The tokenizer pool
/// encodes most prompts. DeepSeek recipe formatters encode their own prompts
/// using the checkpoint tokenizer.
pub(crate) fn load_chat_support(server_args: &ServerArgs) -> Option<ChatFormatter> {
    // Chat needs the tokenizer pool behind it: under `skip_tokenizer_init`
    // there is none (text cannot be submitted), so chat is disabled.
    if server_args.skip_tokenizer_init || server_args.tokenizer_path.is_empty() {
        return None;
    }
    let (mut formatter, error) = sglang_processor::select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: server_args.tokenizer_path.clone(),
        model_path: server_args.model_path.clone(),
        revision: server_args.revision.clone(),
        chat_template: server_args.chat_template.clone(),
        tool_call_parser: server_args.tool_call_parser.clone(),
        reasoning_parser: server_args.reasoning_parser.clone(),
        hf_chat_template_name: None,
    });
    if let Some(error) = error {
        tracing::warn!(%error, "OpenAI chat completions disabled");
    }
    // recipe parses a DeepSeek model's output in place of the server's parsers;
    // Python refuses to start where it cannot.
    let deepseek = formatter.as_ref().map(|formatter| {
        sglang_processor::openai::ChatModel::for_formatter(formatter)
            .deepseek_output(
                server_args.reasoning_parser.as_deref(),
                server_args.tool_call_parser.as_deref(),
            )
            .map(|_| ())
    });
    if let Some(Err(error)) = deepseek {
        tracing::warn!(%error, "OpenAI chat completions disabled");
        return None;
    }
    if server_args.tokenizer_backend == "fastokens"
        && let Some(formatter) = &mut formatter
    {
        match formatter.enable_deepseek_fastokens() {
            Ok(true) => tracing::info!("DeepSeek recipe prompt encoder: fastokens"),
            Ok(false) => {}
            Err(error) => tracing::warn!(
                %error,
                "DeepSeek recipe prompt encoder: using the checkpoint tokenizer"
            ),
        }
    }
    formatter
}

fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

pub(crate) fn unix_seconds_u32() -> u32 {
    u32::try_from(unix_seconds()).unwrap_or(u32::MAX)
}

/// The OpenAI error payload.
pub(crate) fn error_payload(code: StatusCode, message: impl Into<String>) -> serde_json::Value {
    let message = message.into();
    let error_type = if code == StatusCode::UNAUTHORIZED {
        "AuthenticationError"
    } else if code.is_server_error() {
        "InternalServerError"
    } else {
        "BadRequestError"
    };
    serde_json::json!({
        "error": {
            "object": "error",
            "message": message,
            "type": error_type,
            "param": null,
            "code": code.as_u16(),
        }
    })
}

/// Form an OpenAI error response: unary → `code` plus the JSON `body`,
/// streaming → 200 with one SSE error frame + `[DONE]`.
pub(crate) fn openai_error(code: StatusCode, message: impl Into<String>, stream: bool) -> Response {
    error_response(code, error_payload(code, message), stream)
}

/// Drain one submitted request to its terminal output, fold frames, and map
/// semantic failures / truncation to `(status, message)` for the OpenAI error
/// shape. The call owns cancellation and disarms itself.
pub(super) async fn collect_output(mut call: CoreCall) -> Result<CoreOutput, (StatusCode, String)> {
    let mut accumulated = CoreOutput::default();
    let output = loop {
        match call.recv().await {
            Some(CoreEvent::Delta(output)) => accumulated.append_delta(&output),
            Some(CoreEvent::PrefillStarted) => {}
            Some(CoreEvent::Finished(output)) => {
                accumulated.append_delta(&output);
                break accumulated;
            }
            Some(CoreEvent::Failed(error)) => {
                let status = error.http_status();
                return Err((status, error.to_string()));
            }
            None => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "response truncated before completion".into(),
                ));
            }
        }
    };
    Ok(output)
}

/// A JSON request body as `Json` extracts it (the same rejections), with its
/// bytes once read: [`n_error`] reads them, and the request log logs OpenAI
/// requests as the client sent them.
pub(super) struct LoggedJson<T> {
    pub(super) body: Result<Json<T>, JsonRejection>,
    pub(super) raw: Option<Bytes>,
}

impl<T: serde::de::DeserializeOwned> FromRequest<Arc<AppState>> for LoggedJson<T> {
    type Rejection = std::convert::Infallible;

    async fn from_request(
        request: Request,
        state: &Arc<AppState>,
    ) -> Result<Self, Self::Rejection> {
        // `Json` refuses a body that is not JSON before reading it.
        if !json_content_type(request.headers()) {
            let body = Json::from_request(request, state).await;
            return Ok(Self { body, raw: None });
        }
        let raw = match Bytes::from_request(request, state).await {
            Ok(raw) => raw,
            Err(rejection) => {
                return Ok(Self {
                    body: Err(rejection.into()),
                    raw: None,
                });
            }
        };
        let body = Json::from_bytes(&raw);
        Ok(Self {
            body,
            raw: Some(raw),
        })
    }
}

/// The `Content-Type` check of axum's `Json` extractor.
fn json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok()?.parse::<mime::Mime>().ok())
        .is_some_and(|mime| {
            mime.type_() == "application"
                && (mime.subtype() == "json" || mime.suffix().is_some_and(|name| name == "json"))
        })
}

async fn submit_generation(
    state: &AppState,
    headers: &HeaderMap,
    request: GenerateRequest,
    stream: bool,
) -> Result<CoreCall, Response> {
    let received = ReceivedAs::Typed(state.core.logged_headers(headers));
    match state.core.generate(request, received).await {
        Ok(call) => Ok(call),
        // Same `error_response` rule: a committed stream gets 200 plus an
        // SSE error frame + `[DONE]`, not a unary 503 — but with the OpenAI
        // error shape, since this is the OpenAI frontend.
        Err(CoreError::Unavailable) => Err(openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service unavailable",
            stream,
        )),
        // Admission refused the request (the launch's `GenerateValidator`, or
        // a media client error) before any frame: Python answers the
        // tokenizer manager's `ValueError` with a unary 400, for a stream too.
        Err(CoreError::InvalidArgument(message)) => {
            Err(openai_error(StatusCode::BAD_REQUEST, message, false))
        }
        Err(error) => Err(openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            error.to_string(),
            stream,
        )),
    }
}

fn indexed_decode_stream(
    index: usize,
    call: CoreCall,
) -> futures::stream::BoxStream<'static, (usize, CoreEvent)> {
    futures::stream::unfold((call, false), move |(mut call, finished)| async move {
        if finished {
            return None;
        }
        let event = call.recv().await?;
        let finished = event.is_terminal();
        Some(((index, event), (call, finished)))
    })
    .boxed()
}

/// Media is identified by the type of a part in message content. Tool
/// arguments and application metadata can use the same names as media fields.
fn media_parts(messages: &serde_json::Value) -> impl Iterator<Item = &str> {
    messages
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter_map(|part| part["type"].as_str())
        .filter(|kind| sglang_processor::is_media_part_type(kind))
}

use sglang_processor::has_media_parts as contains_media;

/// Media the multimodal pipeline does not take yet: audio and files.
fn contains_audio_or_file(messages: &serde_json::Value) -> bool {
    media_parts(messages).any(|kind| !matches!(kind, "image_url" | "input_image" | "video_url"))
}

/// Why a chat or completions request's `model` cannot be served, if it
/// cannot. Any name is served, as Python's handlers serve it, except the
/// `base-model:adapter` form: there it asks for that LoRA adapter, which
/// this server does not support, so serving the base model instead would
/// silently change the answer. (Python refuses it the same way when LoRA is
/// off.) The served name itself is always accepted, colon or not.
fn model_error(model: &str, served_model_name: &str) -> Option<String> {
    if model == served_model_name {
        return None;
    }
    let (_, adapter) = model.split_once(':')?;
    let adapter = adapter.trim();
    (!adapter.is_empty()).then(|| {
        format!(
            "model `{model}` asks for LoRA adapter `{adapter}`; LoRA is not supported by the Rust server"
        )
    })
}

/// Python's request-model refusal of `n` outside `[1, OPENAI_MAX_N]`, or `null`.
/// Reads raw JSON because `u8` cannot hold every value; long integers decode as `f64`, as in orjson.
fn n_error(body: &[u8]) -> Option<String> {
    // Skipped strings are not checked for UTF-8, so check the whole body.
    let body = std::str::from_utf8(body).ok()?;
    let BodyN(n) = serde_json::from_str(body).ok()?;
    let n = n?.get();
    if n == "null" {
        return Some("n must be an integer".to_owned());
    }
    // serde_json reads a long integer as `f64` and fails past its range.
    let n = serde_json::from_str::<f64>(n).ok()?;
    if n.fract() != 0.0 {
        None
    } else if n < 1.0 {
        Some("n must be at least 1".to_owned())
    } else if n > OPENAI_MAX_N as f64 {
        Some(format!("n must be at most {OPENAI_MAX_N}"))
    } else {
        None
    }
}

/// A JSON object's last `n` member, as orjson keeps it, as its JSON text;
/// the other members are skipped. `BodyRank` in `dp_relay.rs` is the same
/// visitor over `routed_dp_rank`.
struct BodyN<'a>(Option<&'a serde_json::value::RawValue>);

impl<'de> serde::Deserialize<'de> for BodyN<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Members;
        impl<'de> serde::de::Visitor<'de> for Members {
            type Value = BodyN<'de>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<BodyN<'de>, A::Error> {
                let mut n = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "n" {
                        n = Some(map.next_value()?);
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(BodyN(n))
            }
        }
        deserializer.deserialize_map(Members)
    }
}

/// Python's `validate_n`, which runs once the request is logged: `n` within
/// `SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ`, which a negative `cap` disables.
fn batch_n_error(n: u64, cap: i64) -> Option<String> {
    let exceeds = u64::try_from(cap).is_ok_and(|cap| n > cap);
    exceeds.then(|| format!("n must be an integer in [1, {cap}], got {n}."))
}

const SPEC_METRIC_KEYS: [&str; 9] = [
    "spec_accept_rate",
    "spec_accept_length",
    "spec_cap_length",
    "spec_block_accept_length",
    "spec_num_correct_drafts",
    "spec_num_proposed_drafts",
    "spec_verify_ct",
    "spec_correct_drafts_histogram",
    "spec_cap_lens_histogram",
];

/// Python `protocol.SpecTokensDetails`: per-choice speculative decoding
/// statistics extracted from a finished request's `request_stats`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(super) struct SpecTokensDetails {
    pub(super) spec_accept_rate: f64,
    pub(super) spec_accept_length: f64,
    pub(super) spec_cap_length: f64,
    pub(super) spec_block_accept_length: f64,
    pub(super) spec_num_correct_drafts: i64,
    pub(super) spec_num_proposed_drafts: i64,
    pub(super) spec_verify_ct: i64,
    pub(super) spec_correct_drafts_histogram: Vec<i64>,
    pub(super) spec_cap_lens_histogram: Vec<i64>,
}

/// Mirror Python `spec_tokens_details_from_meta_info`: returns `None` when the
/// output carries none of the speculative decoding metric keys.
pub(super) fn spec_tokens_details_from_output(output: &CoreOutput) -> Option<SpecTokensDetails> {
    let stats = &output.extras.as_deref()?.request_stats.as_ref()?.0;
    if !SPEC_METRIC_KEYS.iter().any(|&key| stats.contains_key(key)) {
        return None;
    }
    let float = |key: &str| {
        stats
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0)
    };
    let int = |key: &str| {
        stats
            .get(key)
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0)
    };
    let histogram = |key: &str| {
        stats
            .get(key)
            .and_then(serde_json::Value::as_array)
            .map(|items| items.iter().filter_map(serde_json::Value::as_i64).collect())
            .unwrap_or_default()
    };
    Some(SpecTokensDetails {
        spec_accept_rate: float("spec_accept_rate"),
        spec_accept_length: float("spec_accept_length"),
        spec_cap_length: float("spec_cap_length"),
        spec_block_accept_length: float("spec_block_accept_length"),
        spec_num_correct_drafts: int("spec_num_correct_drafts"),
        spec_num_proposed_drafts: int("spec_num_proposed_drafts"),
        spec_verify_ct: int("spec_verify_ct"),
        spec_correct_drafts_histogram: histogram("spec_correct_drafts_histogram"),
        spec_cap_lens_histogram: histogram("spec_cap_lens_histogram"),
    })
}

/// Build the top-level `sglext` JSON object (`{"spec_tokens_details": ...}`)
/// from per-choice details ordered by choice index, matching Python's
/// `SglExt(spec_tokens_details=...)`: a list when `n > 1`, a single object
/// otherwise, or `None` when no choice reported speculative decoding metrics.
pub(super) fn sglext_spec_value(
    details_by_choice: &[Option<SpecTokensDetails>],
    multiple_samples: bool,
) -> Option<serde_json::Value> {
    let present: Vec<&SpecTokensDetails> = details_by_choice.iter().flatten().collect();
    if present.is_empty() {
        return None;
    }
    let spec_tokens_details = if multiple_samples {
        serde_json::to_value(&present).expect("SpecTokensDetails serializes")
    } else {
        serde_json::to_value(present[0]).expect("SpecTokensDetails serializes")
    };
    Some(serde_json::json!({
        "spec_tokens_details": spec_tokens_details,
    }))
}

#[cfg(test)]
pub(crate) mod test_utils;
