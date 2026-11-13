//! Response pieces shared by the OpenAI endpoints, shaped as Python serializes them.

use std::collections::HashMap;

use serde_json::{Map, Value, json};
use sglang_api_types::api::v1::{
    FinishReason, GenerateMetaInfo, GenerateResponse, GenerateStreamError, finish_reason,
};

use crate::py::python_json;

/// A complete HTTP response the host sends instead of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    pub status: u16,
    pub body: String,
}

/// `ErrorResponse(...).model_dump()`.
pub(super) fn error_body(message: &str, err_type: &str, code: u16) -> Value {
    json!({"object": "error", "message": message, "type": err_type, "param": null, "code": code})
}

/// `OpenAIServingBase.create_error_response`.
pub(super) fn error_reply(message: &str, err_type: &str, code: u16) -> Reply {
    Reply {
        status: code,
        body: error_body(message, err_type, code).to_string(),
    }
}

/// `OpenAIServingBase.create_streaming_error_response`, as an SSE event.
pub(super) fn stream_error_event(message: &str, err_type: &str, code: u16) -> String {
    let error = json!({"error": error_body(message, err_type, code)});
    format!("data: {}\n\n", python_json(&error, true))
}

/// A native `/generate` error's message, OpenAI type and status. Python's
/// `/generate` sends no code (a ValueError, so a 400); an engine that sends one
/// keeps its status, typed as `create_error_response` types it.
fn engine_error_parts(error: GenerateStreamError) -> (String, String, u16) {
    let error = error.error.unwrap_or_default();
    let code = u16::try_from(error.code)
        .ok()
        .filter(|code| (400..600).contains(code))
        .unwrap_or(400);
    let err_type = match code {
        400 => "BadRequestError".to_owned(),
        _ => code.to_string(),
    };
    (error.message, err_type, code)
}

/// The OpenAI reply for a native `/generate` error.
pub(super) fn engine_error_reply(error: GenerateStreamError) -> Reply {
    let (message, err_type, code) = engine_error_parts(error);
    error_reply(&message, &err_type, code)
}

/// Python's answer when the engine output lacks what the OpenAI layer reads.
pub(super) fn malformed_output_reply(missing: &str) -> Reply {
    let message = format!("Internal server error: '{missing}'");
    error_reply(&message, "InternalServerError", 500)
}

/// `HTTPStatus(code).name` for an error status, as Python 3.12 names it.
pub(super) fn http_status_name(code: u64) -> Option<&'static str> {
    Some(match code {
        400 => "BAD_REQUEST",
        401 => "UNAUTHORIZED",
        402 => "PAYMENT_REQUIRED",
        403 => "FORBIDDEN",
        404 => "NOT_FOUND",
        405 => "METHOD_NOT_ALLOWED",
        406 => "NOT_ACCEPTABLE",
        407 => "PROXY_AUTHENTICATION_REQUIRED",
        408 => "REQUEST_TIMEOUT",
        409 => "CONFLICT",
        410 => "GONE",
        411 => "LENGTH_REQUIRED",
        412 => "PRECONDITION_FAILED",
        413 => "REQUEST_ENTITY_TOO_LARGE",
        414 => "REQUEST_URI_TOO_LONG",
        415 => "UNSUPPORTED_MEDIA_TYPE",
        416 => "REQUESTED_RANGE_NOT_SATISFIABLE",
        417 => "EXPECTATION_FAILED",
        418 => "IM_A_TEAPOT",
        421 => "MISDIRECTED_REQUEST",
        422 => "UNPROCESSABLE_ENTITY",
        423 => "LOCKED",
        424 => "FAILED_DEPENDENCY",
        425 => "TOO_EARLY",
        426 => "UPGRADE_REQUIRED",
        428 => "PRECONDITION_REQUIRED",
        429 => "TOO_MANY_REQUESTS",
        431 => "REQUEST_HEADER_FIELDS_TOO_LARGE",
        451 => "UNAVAILABLE_FOR_LEGAL_REASONS",
        500 => "INTERNAL_SERVER_ERROR",
        501 => "NOT_IMPLEMENTED",
        502 => "BAD_GATEWAY",
        503 => "SERVICE_UNAVAILABLE",
        504 => "GATEWAY_TIMEOUT",
        505 => "HTTP_VERSION_NOT_SUPPORTED",
        506 => "VARIANT_ALSO_NEGOTIATES",
        507 => "INSUFFICIENT_STORAGE",
        508 => "LOOP_DETECTED",
        510 => "NOT_EXTENDED",
        511 => "NETWORK_AUTHENTICATION_REQUIRED",
        _ => return None,
    })
}

/// `UsageProcessor.calculate_token_usage`, dumped as `UsageInfo`.
pub(super) fn usage(prompt: u64, completion: u64, reasoning: u64, cached: Option<u64>) -> Value {
    json!({
        "prompt_tokens": prompt,
        "total_tokens": prompt + completion,
        "completion_tokens": completion,
        "prompt_tokens_details": cached.map(|n| json!({"cached_tokens": n})),
        "reasoning_tokens": reasoning,
        // OpenAI's place for the reasoning count; always set, so 0 means no reasoning.
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    })
}

pub(super) fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The non-streaming response over `ret`, the `/generate` items for `choices`.
/// Prompt and cached tokens count once per prompt, i.e. every `n`-th item.
pub(super) fn unary_reply(
    ret: &[GenerateResponse],
    n: usize,
    cache_report: bool,
    object: &str,
    model: &str,
    choices: Vec<Value>,
) -> Option<Reply> {
    let response = unary_response(ret, n, cache_report, object, model, choices)?;
    Some(Reply {
        status: 200,
        body: response.to_string(),
    })
}

/// The cached tokens of `ret`, counted once per prompt.
pub(super) fn cached_per_prompt(ret: &[GenerateResponse], n: usize) -> u64 {
    ret.iter()
        .step_by(n)
        .filter_map(|r| r.meta_info.as_ref())
        .map(|m| u64::from(m.cached_tokens))
        .sum()
}

/// [`unary_reply`]'s response body, for a wire that reshapes it.
pub(super) fn unary_response(
    ret: &[GenerateResponse],
    n: usize,
    cache_report: bool,
    object: &str,
    model: &str,
    choices: Vec<Value>,
) -> Option<Value> {
    let first = ret.first()?.meta_info.as_ref();
    let sum = |stride: usize, field: fn(&GenerateMetaInfo) -> u64| -> u64 {
        ret.iter()
            .step_by(stride)
            .filter_map(|r| r.meta_info.as_ref())
            .map(field)
            .sum()
    };
    let cached = cache_report.then(|| cached_per_prompt(ret, n));
    let mut metadata = json!({"weight_version": first.and_then(|m| m.weight_version.as_deref())});
    if let Some(meta) = first.filter(|m| !m.weight_versions.is_empty()) {
        metadata["weight_versions"] = json!(meta.weight_versions);
    }
    Some(json!({
        "id": first.map(|m| &m.id),
        "object": object,
        "created": now(),
        "model": model,
        "choices": choices,
        "usage": usage(sum(n, |m| u64::from(m.prompt_tokens)), sum(1, |m| m.completion_tokens), sum(1, |m| m.reasoning_tokens), cached),
        "metadata": metadata,
    }))
}

/// Stream state both endpoints keep: whether it started, stopped or failed,
/// and each choice's latest token counts.
#[derive(Default)]
pub(super) struct StreamState {
    pub started: bool,
    pub stopped: bool,
    pub failed: bool,
    pub done: bool,
    pub last_id: String,
    /// Per choice: characters of cumulative text and logprobs already sent.
    pub text_offsets: HashMap<u64, usize>,
    pub logprob_counts: HashMap<u64, usize>,
    prompt: HashMap<u64, u64>,
    completion: HashMap<u64, u64>,
    reasoning: HashMap<u64, u64>,
    cached: HashMap<u64, u64>,
}

impl StreamState {
    /// An engine error replaces the reply until the first chunk has been sent.
    pub(super) fn error(&mut self, error: GenerateStreamError) -> Result<Vec<String>, Reply> {
        let (message, err_type, code) = engine_error_parts(error);
        if !self.started {
            // Python's `/generate` streams a scheduler abort as a frame and
            // sends only 400 error frames, so a 500 is a host's own failure:
            // `handle_request`'s generic `InternalServerError`.
            if code == 500 {
                let message = format!("Internal server error: {message}");
                return Err(error_reply(&message, "InternalServerError", code));
            }
            return Err(error_reply(&message, &err_type, code));
        }
        self.failed = true;
        // Mid-stream, Python's abort event is typed by the status's name.
        let event_type = match code {
            400 => None,
            _ => http_status_name(code.into()),
        };
        Ok(vec![stream_error_event(
            &message,
            event_type.unwrap_or(&err_type),
            code,
        )])
    }

    /// An abort or error just ended the stream; Python stops there, without
    /// waiting for the other choices.
    pub(super) fn ending(&self) -> bool {
        !self.done && (self.stopped || self.failed)
    }

    /// Record the frame's id and choice `index`'s token counts.
    pub(super) fn record(&mut self, index: u64, meta: &GenerateMetaInfo) {
        self.last_id.clone_from(&meta.id);
        self.prompt.insert(index, u64::from(meta.prompt_tokens));
        self.completion.insert(index, meta.completion_tokens);
        self.reasoning.insert(index, meta.reasoning_tokens);
        self.cached.insert(index, u64::from(meta.cached_tokens));
    }

    /// Choice `index`'s usage, for `continuous_usage_stats`.
    pub(super) fn choice_usage(&self, index: u64, cache_report: bool) -> Value {
        let cached = cache_report.then(|| self.cached[&index]);
        usage(
            self.prompt[&index],
            self.completion[&index],
            self.reasoning[&index],
            cached,
        )
    }

    /// Choice `index`'s usage with its cached tokens whatever the cache report,
    /// and those tokens; zero for a choice no frame reached.
    pub(super) fn reported_choice_usage(&self, index: u64) -> (Value, u64) {
        let count = |map: &HashMap<u64, u64>| map.get(&index).copied().unwrap_or(0);
        let cached = count(&self.cached);
        let usage = usage(
            count(&self.prompt),
            count(&self.completion),
            count(&self.reasoning),
            Some(cached),
        );
        (usage, cached)
    }

    /// The final usage chunk's; prompt and cached tokens count once per prompt.
    pub(super) fn total_usage(&self, n: usize, cache_report: bool) -> Value {
        let cached = cache_report.then(|| self.cached_per_prompt(n));
        usage(
            per_prompt(&self.prompt, n),
            self.completion.values().sum(),
            self.reasoning.values().sum(),
            cached,
        )
    }

    /// The cached tokens of the stream, counted once per prompt.
    pub(super) fn cached_per_prompt(&self, n: usize) -> u64 {
        per_prompt(&self.cached, n)
    }
}

/// The counts of every `n`-th choice, one per prompt.
fn per_prompt(map: &HashMap<u64, u64>, n: usize) -> u64 {
    map.iter()
        .filter(|(i, _)| *i % n as u64 == 0)
        .map(|(_, v)| v)
        .sum()
}

/// `model_dump_json(exclude_none=True)`: drop `null` fields, recursively.
pub(super) fn without_nulls(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k, without_nulls(v)))
                .collect::<Map<_, _>>(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(without_nulls).collect()),
        other => other,
    }
}

pub(super) fn finish_fields(reason: Option<&FinishReason>) -> (Option<String>, Value) {
    let Some(reason) = reason else {
        return (None, Value::Null);
    };
    let matched = match reason.kind.as_ref() {
        Some(finish_reason::Kind::Stop(stop)) => json!(stop.matched),
        Some(finish_reason::Kind::Unknown(raw)) => {
            // The shared API retains unknown finish reasons as raw JSON.
            let value: Value = serde_json::from_str(raw).unwrap_or_default();
            return (
                value.get("type").and_then(Value::as_str).map(str::to_owned),
                value.get("matched").cloned().unwrap_or(Value::Null),
            );
        }
        _ => Value::Null,
    };
    (reason.kind_name().map(|kind| kind.into_owned()), matched)
}

/// An abort carrying an `HTTPStatus` (timeout, OOM, validation), which ends the
/// stream as an error; a graceful abort has none.
pub(super) fn abort_status(reason: Option<&FinishReason>) -> Option<(u16, &str)> {
    let finish_reason::Kind::Abort(abort) = reason?.kind.as_ref()? else {
        return None;
    };
    let code = u16::try_from(abort.status_code?).ok()?;
    http_status_name(code.into())?;
    let message = abort.message.as_deref().unwrap_or("Generation aborted.");
    Some((code, message))
}

/// `_KimiK3StreamWire.check_abort`: before a K3 stream starts, a client error
/// is the reply, as the `HTTPException` handler shapes it.
pub(super) fn client_abort_reply(reason: Option<&FinishReason>) -> Option<Reply> {
    let (code, message) = abort_status(reason)?;
    (code < 500).then(|| error_reply(message, &code.to_string(), code))
}

pub(super) fn abort_event(reason: Option<&FinishReason>) -> Option<String> {
    let (code, message) = abort_status(reason)?;
    Some(stream_error_event(
        message,
        http_status_name(code.into())?,
        code,
    ))
}

pub(super) fn logprob_slice<T>(items: &[T], prev: usize, total: usize, incremental: bool) -> &[T] {
    if incremental {
        items
    } else {
        let start = prev.min(items.len());
        &items[start..start + total.saturating_sub(prev).min(items.len() - start)]
    }
}

/// `output_token_logprobs_length`, or, for frames without it, the count the
/// frame's list implies.
pub(super) fn logprobs_length(meta: &GenerateMetaInfo, prev: usize, incremental: bool) -> usize {
    if let Some(length) = meta.output_token_logprobs_length {
        return length as usize;
    }
    let listed = meta
        .output_token_logprobs
        .as_ref()
        .map_or(0, |logprobs| logprobs.entries.len());
    if incremental { prev + listed } else { listed }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_report_keeps_zero_cached_tokens() {
        let details = |cached| usage(3, 2, 0, cached)["prompt_tokens_details"].clone();
        assert_eq!(details(Some(0)), json!({"cached_tokens": 0}));
        assert_eq!(details(None), Value::Null);
    }
}
