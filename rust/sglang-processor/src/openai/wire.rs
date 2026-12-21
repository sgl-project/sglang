//! Response pieces shared by the OpenAI endpoints, shaped as Python serializes them.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashMap};

use serde_json::{Map, Value, json};
use sglang_api_types::api::v1::{
    ErrorBody, FinishReason, GenerateMetaInfo, GenerateResponse, GenerateStreamError,
    LogprobEntries, finish_reason,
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
    let first = ret.first()?.meta_info.as_ref();
    let sum = |stride: usize, field: fn(&GenerateMetaInfo) -> u64| -> u64 {
        ret.iter()
            .step_by(stride)
            .filter_map(|r| r.meta_info.as_ref())
            .map(field)
            .sum()
    };
    let cached = cache_report.then(|| sum(n, |m| u64::from(m.cached_tokens)));
    let mut metadata = json!({"weight_version": first.and_then(|m| m.weight_version.as_deref())});
    if let Some(meta) = first.filter(|m| !m.weight_versions.is_empty()) {
        metadata["weight_versions"] = json!(meta.weight_versions);
    }
    let response = json!({
        "id": first.map(|m| &m.id),
        "object": object,
        "created": now(),
        "model": model,
        "choices": choices,
        "usage": usage(sum(n, |m| u64::from(m.prompt_tokens)), sum(1, |m| m.completion_tokens), sum(1, |m| m.reasoning_tokens), cached),
        "metadata": metadata,
    });
    Some(Reply {
        status: 200,
        body: response.to_string(),
    })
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

    /// The final usage chunk's; prompt and cached tokens count once per prompt.
    pub(super) fn total_usage(&self, n: usize, cache_report: bool) -> Value {
        let per_prompt = |map: &HashMap<u64, u64>| -> u64 {
            map.iter()
                .filter(|(i, _)| *i % n as u64 == 0)
                .map(|(_, v)| v)
                .sum()
        };
        let cached = cache_report.then(|| per_prompt(&self.cached));
        usage(
            per_prompt(&self.prompt),
            self.completion.values().sum(),
            self.reasoning.values().sum(),
            cached,
        )
    }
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

fn abort_status(reason: Option<&FinishReason>) -> Option<(u16, &str)> {
    let finish_reason::Kind::Abort(abort) = reason?.kind.as_ref()? else {
        return None;
    };
    Some((
        u16::try_from(abort.status_code?).ok()?,
        abort.message.as_deref().unwrap_or("Generation aborted."),
    ))
}

/// The error the engine answers a buffered request with when `frame` is an
/// abort that carries a status.
pub(super) fn abort_error(frame: &GenerateResponse) -> Option<GenerateStreamError> {
    let reason = frame.meta_info.as_ref()?.finish_reason.as_ref();
    let (code, message) = abort_status(reason)?;
    let error = ErrorBody {
        message: message.to_owned(),
        code: code.into(),
        ..Default::default()
    };
    Some(GenerateStreamError {
        error: Some(error),
        index: frame.index,
    })
}

pub(super) fn client_abort_reply(reason: Option<&FinishReason>) -> Option<Reply> {
    let (code, message) = abort_status(reason)?;
    (400..500)
        .contains(&code)
        .then(|| error_reply(message, &code.to_string(), code))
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

/// The buffered `/generate` output of a streamed request: one item per
/// choice, in choice order. A cumulative stream's last frame is the choice's
/// output; `incremental` frames are deltas and are joined. An abort with a
/// status is the error the engine answers a buffered request with.
pub(super) fn fold_stream(
    frames: impl IntoIterator<Item = Result<GenerateResponse, GenerateStreamError>>,
    incremental: bool,
) -> Vec<Result<GenerateResponse, GenerateStreamError>> {
    let mut choices: BTreeMap<u32, Result<GenerateResponse, GenerateStreamError>> = BTreeMap::new();
    for frame in frames {
        let (index, frame) = match frame {
            Ok(frame) => {
                let index = frame.index.unwrap_or(0);
                match abort_error(&frame) {
                    Some(error) => (index, Err(error)),
                    None => (index, Ok(frame)),
                }
            }
            Err(error) => (error.index.unwrap_or(0), Err(error)),
        };
        match choices.entry(index) {
            Entry::Vacant(choice) => _ = choice.insert(frame),
            Entry::Occupied(mut choice) => {
                // A choice's first error stands.
                if let Ok(earlier) = choice.get_mut() {
                    let earlier = std::mem::take(earlier);
                    *choice.get_mut() = frame.map(|frame| join_frames(earlier, frame, incremental));
                }
            }
        }
    }
    choices.into_values().collect()
}

/// `later` after `earlier` for one choice. The prompt's token ids and
/// logprobs come with the first frame that has them.
fn join_frames(
    earlier: GenerateResponse,
    mut later: GenerateResponse,
    incremental: bool,
) -> GenerateResponse {
    if incremental {
        let mut text = earlier.text;
        text.push_str(&later.text);
        later.text = text;
        if let Some(mut ids) = earlier.output_ids {
            ids.ids
                .extend(later.output_ids.take().unwrap_or_default().ids);
            later.output_ids = Some(ids);
        }
    }
    later.prompt_token_ids = later.prompt_token_ids.or(earlier.prompt_token_ids);
    let (Some(earlier), meta) = (earlier.meta_info, &mut later.meta_info) else {
        return later;
    };
    let meta = meta.get_or_insert_with(Default::default);
    if incremental {
        if let Some(mut logprobs) = earlier.output_token_logprobs {
            let later = meta.output_token_logprobs.take().unwrap_or_default();
            logprobs.entries.extend(later.entries);
            meta.output_token_logprobs = Some(logprobs);
        }
        let join = |earlier: Vec<_>, later: &mut Vec<_>| {
            let rest = std::mem::replace(later, earlier);
            later.extend(rest);
        };
        join(earlier.output_top_logprobs, &mut meta.output_top_logprobs);
        join(
            earlier.output_token_ids_logprobs,
            &mut meta.output_token_ids_logprobs,
        );
    }
    let unlisted =
        |logprobs: &Option<LogprobEntries>| logprobs.as_ref().is_none_or(|l| l.entries.is_empty());
    if unlisted(&meta.input_token_logprobs) && !unlisted(&earlier.input_token_logprobs) {
        meta.input_token_logprobs = earlier.input_token_logprobs;
    }
    keep_earlier(earlier.input_top_logprobs, &mut meta.input_top_logprobs);
    keep_earlier(
        earlier.input_token_ids_logprobs,
        &mut meta.input_token_ids_logprobs,
    );
    later
}

fn keep_earlier<T>(earlier: Vec<T>, later: &mut Vec<T>) {
    if later.is_empty() {
        *later = earlier;
    }
}

#[cfg(test)]
mod tests {
    use sglang_api_types::api::v1::{FinishAbort, TokenIds};

    use super::*;

    fn frame(index: u32, text: &str, ids: &[i64], logprobs: usize) -> GenerateResponse {
        GenerateResponse {
            text: text.into(),
            index: Some(index),
            output_ids: Some(TokenIds { ids: ids.to_vec() }),
            meta_info: Some(GenerateMetaInfo {
                completion_tokens: ids.len() as u64,
                output_token_logprobs: Some(LogprobEntries {
                    entries: vec![Default::default(); logprobs],
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn folded(frames: Vec<GenerateResponse>, incremental: bool) -> Vec<(String, Vec<i64>, usize)> {
        fold_stream(frames.into_iter().map(Ok), incremental)
            .into_iter()
            .map(|choice| {
                let choice = choice.unwrap();
                let meta = choice.meta_info.unwrap();
                (
                    choice.text,
                    choice.output_ids.unwrap().ids,
                    meta.output_token_logprobs.unwrap().entries.len(),
                )
            })
            .collect()
    }

    /// A buffered client gets the same output whichever way the engine
    /// streams, with the choices in order.
    #[test]
    fn a_stream_folds_to_one_output_per_choice() {
        let cumulative = vec![
            frame(1, "x", &[7], 1),
            frame(0, "a", &[1], 1),
            frame(0, "ab", &[1, 2], 2),
        ];
        let deltas = vec![
            frame(1, "x", &[7], 1),
            frame(0, "a", &[1], 1),
            frame(0, "b", &[2], 1),
        ];
        let expected = vec![
            ("ab".to_owned(), vec![1, 2], 2),
            ("x".to_owned(), vec![7], 1),
        ];

        assert_eq!(folded(cumulative, false), expected);
        assert_eq!(folded(deltas, true), expected);
    }

    #[test]
    fn the_first_frame_keeps_the_prompt_fields() {
        let mut first = frame(0, "a", &[1], 0);
        first.prompt_token_ids = Some(TokenIds { ids: vec![9] });
        first.meta_info.as_mut().unwrap().input_token_logprobs = Some(LogprobEntries {
            entries: vec![Default::default()],
        });

        // A later frame that lists no prompt logprobs does not clear them.
        let mut last = frame(0, "ab", &[1, 2], 0);
        last.meta_info.as_mut().unwrap().input_token_logprobs = Some(Default::default());

        let choice = fold_stream([Ok(first), Ok(last)], false)
            .pop()
            .unwrap()
            .unwrap();

        assert_eq!(choice.prompt_token_ids.unwrap().ids, [9]);
        let logprobs = choice.meta_info.unwrap().input_token_logprobs.unwrap();
        assert_eq!(logprobs.entries.len(), 1);
    }

    /// The engine answers a buffered request it aborted with the abort's
    /// status, not with the text generated so far.
    #[test]
    fn an_abort_with_a_status_is_the_choices_error() {
        let mut aborted = frame(0, "ab", &[1, 2], 0);
        let abort = FinishAbort {
            message: Some("OOM".into()),
            status_code: Some(503),
            ..Default::default()
        };
        aborted.meta_info.as_mut().unwrap().finish_reason = Some(FinishReason {
            kind: Some(finish_reason::Kind::Abort(Box::new(abort))),
        });

        let choice = fold_stream([Ok(frame(0, "a", &[1], 0)), Ok(aborted)], false).pop();

        let error = choice.unwrap().unwrap_err().error.unwrap();
        assert_eq!((error.code, error.message.as_str()), (503, "OOM"));
    }

    #[test]
    fn cache_report_keeps_zero_cached_tokens() {
        let details = |cached| usage(3, 2, 0, cached)["prompt_tokens_details"].clone();
        assert_eq!(details(Some(0)), json!({"cached_tokens": 0}));
        assert_eq!(details(None), Value::Null);
    }
}
