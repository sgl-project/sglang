//! Chat completions through sglang-processor's port of Python's OpenAI layer:
//! the chat body is lowered to a `/generate` body and the reply built from its
//! frames. Requests the processor does not reproduce go to `chat.rs`.

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, StatusCode, header::CONTENT_TYPE};
use axum::response::{IntoResponse, Response};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Map, Value};
use sglang_api_types::api::v1::{GenerateResponse, GenerateStreamError};
use sglang_processor::dynamo_tokenizers::{DecodeResult, Tokenizer};
use sglang_processor::openai::{
    ChatModel, ChatResponder, OpenAiHeaders, OpenAiSettings, OpenAiTokenizer, ROUTING_KEY_HEADER,
    Reply, TokenPieces, lower_chat,
};
use sglang_processor::{DynamoTokenizer, TemplateArgs, TemplateError};

use super::super::request_headers::apply_header_overrides;
use super::chat::ChatBody;
use super::pd_routing::HintRoute;
use super::template::RenderedChat;
use super::{AppState, ChatFormatter, batch_n_error, prefill_received_ts};
use crate::api_server::core::{CoreError, OpenAiRequest, ReceivedAs};
use crate::api_server::http::native_api::{
    GenerateItem, RequestState, RequestTiming, drain_unary_frame, generate_requests,
    generation_event_stream_with,
};
use crate::message::config::ServerArgs;
use crate::message::request::{check_prompt_copies, max_batch_reqs_per_http_req};
use crate::utils::error::Error;

/// The server facts and tokenizer the processor's chat layer reads.
pub struct OpenAiChat {
    settings: OpenAiSettings,
    model: ChatModel,
    tokenizer: Arc<DynamoTokenizer>,
    /// Token text and bytes for logprobs.
    pieces: Arc<dyn OpenAiTokenizer>,
}

struct LogprobPieces {
    tokenizer: Tokenizer,
    /// `None` for a tokenizer without `tokenizer.json` (tiktoken).
    pieces: Option<TokenPieces>,
}

impl OpenAiTokenizer for LogprobPieces {
    fn decode(&self, ids: &[u32]) -> Option<String> {
        match self.tokenizer.decode(ids, true).ok()? {
            DecodeResult::Complete(text) | DecodeResult::Partial(text) => Some(text),
        }
    }

    fn byte_level_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.pieces.as_ref()?.byte_level_bytes(id)
    }
}

impl OpenAiChat {
    pub fn new(
        server_args: &ServerArgs,
        formatter: &ChatFormatter,
        tokenizer: Arc<DynamoTokenizer>,
    ) -> Self {
        let defaults = &server_args.model_config.default_sampling_params;
        let generation_config: Map<String, Value> = [
            ("temperature", defaults.temperature.map(Value::from)),
            ("top_p", defaults.top_p.map(Value::from)),
            ("top_k", defaults.top_k.map(Value::from)),
            ("min_p", defaults.min_p.map(Value::from)),
            (
                "repetition_penalty",
                defaults.repetition_penalty.map(Value::from),
            ),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_owned(), value?)))
        .collect();
        let revision = server_args.revision.as_deref();
        let pieces = sglang_processor::resolve_model_file(
            &server_args.tokenizer_path,
            revision,
            "tokenizer.json",
        )
        .and_then(|file| std::fs::read(file).ok())
        .and_then(|json| serde_json::from_slice(&json).ok())
        .map(|json| TokenPieces::from_tokenizer_json(&json));
        let pieces = Arc::new(LogprobPieces {
            tokenizer: tokenizer.tokenizer().clone(),
            pieces,
        });
        Self {
            settings: OpenAiSettings {
                allow_auto_truncate: server_args.allow_auto_truncate,
                default_chat_template_kwargs: Some(
                    server_args
                        .default_chat_template_kwargs
                        .iter()
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect(),
                ),
                enable_cache_report: server_args.enable_cache_report,
                incremental_streaming_output: server_args.incremental_streaming_output,
                reasoning_parser: server_args.reasoning_parser.clone(),
                served_model_name: Some(server_args.served_model_name.clone()),
                stream_response_default_include_usage: server_args
                    .stream_response_default_include_usage,
                tool_call_parser: server_args.tool_call_parser.clone(),
                ..Default::default()
            },
            model: ChatModel {
                context_length: Some(server_args.model_config.context_len),
                generation_config,
                ..super::chat::served_chat_model(Some(formatter), server_args)
            },
            tokenizer,
            pieces,
        }
    }

    /// The prompt ids Python's chat layer encodes for `request`.
    fn render(
        &self,
        formatter: &ChatFormatter,
        request: &Value,
        defaults: &super::ChatTemplateKwargs,
    ) -> Option<Vec<u32>> {
        if let Some(ids) = formatter.encode_request(request.clone(), defaults) {
            return ids.ok();
        }
        // Only the template needs the typed request, so a body the SGLang path
        // renders need not fit Dynamo's stricter type.
        let (prompt, continuation) = match formatter.render_request(request.clone(), defaults) {
            Err(TemplateError::NeedsRenderFallback { .. }) => {
                let ChatBody { request: chat, raw } = ChatBody::deserialize(request).ok()?;
                let args = TemplateArgs::new(&raw, defaults);
                formatter.render_template(&chat.request, &args).ok()?
            }
            rendered => rendered.ok()?,
        };
        let rendered = RenderedChat {
            prompt,
            continuation,
            ids: None,
        };
        let ids = rendered.encode(&*self.tokenizer).ok()?;
        Some(ids.into_iter().map(|id| id as u32).collect())
    }
}

/// Serve a chat body through the processor, or `None` to leave it to the
/// Dynamo-typed handler.
pub(super) async fn chat(
    state: &Arc<AppState>,
    headers: &HeaderMap,
    body: &Bytes,
) -> Option<Response> {
    state.openai_chat.as_ref()?;
    let header = |name: &str| headers.get(name)?.to_str().ok().map(str::to_owned);
    let routing_key = header(ROUTING_KEY_HEADER);
    let sglext_ids = ["x-sglext-return-input-ids", "x-sglext-return-output-ids"]
        .into_iter()
        .any(|name| header(name).as_deref() == Some("1"));
    let (mut generate, mut responder) = lower(state, body.clone(), routing_key, sglext_ids).await?;
    // Python logs the request once it validates, before adapting it.
    state
        .core
        .log_openai_request(OpenAiRequest::ChatCompletion, body, headers);

    let stream = generate["stream"] == true;
    let n = generate["sampling_params"]["n"].as_u64().unwrap_or(1);
    if let Some(message) = batch_n_error(n, max_batch_reqs_per_http_req()) {
        return Some(error_response(StatusCode::BAD_REQUEST, &message));
    }
    if let Err(error) = copy_prompt_per_choice(&mut generate) {
        return Some(error_response(StatusCode::BAD_REQUEST, &error.to_string()));
    }
    // Python's `adapted_request` takes the router's override headers.
    if state.server_args.enable_request_header_overrides
        && let Err(error) = apply_header_overrides(&mut generate, headers)
    {
        // `apply_header_overrides` raises `HTTPException(400)`, typed by its status.
        return Some(typed_error_response(StatusCode::BAD_REQUEST, "400", &error));
    }
    let prefill_received = match prefill_received_ts(state, headers) {
        Ok(timestamp) => timestamp,
        Err(error) => return Some(typed_error_response(StatusCode::BAD_REQUEST, "400", &error)),
    };
    // Below the override header, `X-Data-Parallel-Rank` names the DP rank.
    match HintRoute::ChatCompletions
        .header_rank(headers, state.server_args.enable_request_header_overrides)
    {
        Ok(Some(rank)) => generate["routed_dp_rank"] = rank.into(),
        Ok(None) => {}
        Err(error) => {
            return Some(typed_error_response(StatusCode::BAD_REQUEST, "400", &error));
        }
    }
    // Failures before the first frame answer unary even for a stream: Python
    // awaits the first chunk before it starts the stream.
    let (mut requests, is_batch) = match generate_requests(state, generate) {
        Ok(requests) => requests,
        Err((code, message, _)) => return Some(error_response(code, &message)),
    };
    for request in &mut requests {
        request.prefill_received_ts = prefill_received;
    }
    let timing = RequestTiming::new();
    let request_states: Vec<RequestState> = requests
        .iter()
        .map(|request| RequestState::new(state, request, headers, None, timing.clone()))
        .collect();
    let received = ReceivedAs::Typed(state.core.logged_headers(headers));
    let calls: Vec<_> = match state.core.generate_batch(requests, received).await {
        Ok(calls) => calls.into_iter().zip(request_states).collect(),
        Err(error) => return Some(error_response(error.http_status(), &error.to_string())),
    };

    if !stream {
        // One failed choice fails the request, as Python's batch does; the
        // unfinished choices are dropped, which cancels them.
        let drained = futures::future::try_join_all(calls.into_iter().map(
            |(mut call, request)| async move {
                let rid = call.public_id().to_owned();
                drain_unary_frame(&mut call, &rid, request)
                    .await
                    .map(|frame| GenerateItem::Frame(Box::new(frame)))
            },
        ))
        .await;
        let items = match drained {
            Ok(items) => items,
            Err(error) => return Some(call_error_response(&error)),
        };
        // Every item is a frame: a failed one answered above.
        let output = items
            .iter()
            .map(|item| {
                let value = serde_json::to_value(item).expect("api.v1 types serialize to JSON");
                serde_json::from_value::<GenerateResponse>(value)
            })
            .collect::<Result<Vec<_>, _>>();
        return Some(
            match output.ok().and_then(|output| responder.unary(output)) {
                Some(reply) => reply_response(reply),
                None => error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "unreadable /generate response",
                ),
            },
        );
    }

    let incremental = state.server_args.incremental_streaming_output;
    let frames = generation_event_stream_with(calls, incremental, is_batch, python_error_frame);
    let mut frames = Box::pin(frames);
    // An error before the first frame answers the whole request, as on Python.
    let mut first = Vec::new();
    while first.is_empty() && !responder.done() {
        let Some(data) = frames.next().await else {
            break;
        };
        match stream_data(&mut responder, &data) {
            Ok(events) => first = events,
            Err(reply) => return Some(reply_response(reply)),
        }
    }
    let events = async_stream::stream! {
        for event in first {
            yield Ok::<_, Infallible>(event);
        }
        while !responder.done() {
            let Some(data) = frames.next().await else {
                break;
            };
            for event in stream_data(&mut responder, &data).unwrap_or_default() {
                yield Ok(event);
            }
        }
    };
    Some(
        (
            [(CONTENT_TYPE, "text/event-stream; charset=utf-8")],
            Body::from_stream(events),
        )
            .into_response(),
    )
}

/// A `/generate` item as the processor reads it: a frame, or its error body.
fn generate_result(
    value: Value,
) -> serde_json::Result<Result<GenerateResponse, GenerateStreamError>> {
    if value.get("error").is_some() {
        serde_json::from_value(value).map(Err)
    } else {
        serde_json::from_value(value).map(Ok)
    }
}

/// One `/generate` stream event, through to the `[DONE]` that ends it.
fn stream_data(responder: &mut ChatResponder, data: &str) -> Result<Vec<String>, Reply> {
    if data == "[DONE]" {
        return Ok(responder.stream_end());
    }
    match serde_json::from_str(data).and_then(generate_result) {
        Ok(output) => responder.stream_data(output),
        Err(_) => Ok(Vec::new()),
    }
}

/// The prompt ids lowered chat would send for a chat `body`, or `None` where
/// chat leaves the request to the typed handler.
pub(super) async fn prompt_ids(state: &Arc<AppState>, body: Bytes) -> Option<Vec<i64>> {
    let (generate, _) = lower(state, body, None, false).await?;
    generate["input_ids"]
        .as_array()?
        .iter()
        .map(Value::as_i64)
        .collect()
}

/// [`lower_chat`] with this server's processor, as JSON, under the request's
/// routing key and sglext-ids header.
async fn lower(
    state: &Arc<AppState>,
    body: Bytes,
    routing_key: Option<String>,
    sglext_ids: bool,
) -> Option<(Value, ChatResponder)> {
    let state = state.clone();
    // Rendering and tokenizing are CPU work, kept off the async workers.
    let (generate, responder) = tokio::task::spawn_blocking(move || {
        let openai = state.openai_chat.as_ref()?;
        let formatter = state.chat_formatter.as_ref()?;
        let headers = OpenAiHeaders {
            routing_key: routing_key.as_deref(),
            custom_labels: None,
            sglext_ids,
        };
        let defaults = &state.server_args.default_chat_template_kwargs;
        let render = |request: &Value| openai.render(formatter, request, defaults);
        lower_chat(
            &body,
            &headers,
            &openai.settings,
            &openai.model,
            render,
            Some(openai.pieces.clone()),
        )
        .ok()
    })
    .await
    .ok()??;
    let generate = serde_json::to_value(generate).expect("api.v1 types serialize to JSON");
    Some((generate, responder))
}

/// A prompt's fields whose list form is repeated with it across `n` choices.
const PROMPT_LIST_FIELDS: [&str; 6] = [
    "bootstrap_host",
    "bootstrap_port",
    "bootstrap_room",
    "extra_key",
    "cache_salt",
    "lora_path",
];

/// The core samples one sequence per request, so `n` choices are a batch of
/// the prompt, whose indexed frames are what Python's `n` streams.
fn copy_prompt_per_choice(generate: &mut Value) -> Result<(), Error> {
    let n = generate["sampling_params"]["n"].as_u64().unwrap_or(1);
    let n = usize::try_from(n).unwrap_or(usize::MAX);
    if n <= 1 {
        return Ok(());
    }
    // Bounded before the copy: a huge `n`, or a large list field, would overflow
    // or exhaust the allocation.
    let ids = generate["input_ids"].as_array().map_or(0, Vec::len);
    let fields: Vec<&Value> = PROMPT_LIST_FIELDS
        .iter()
        .map(|key| &generate[*key])
        .filter(|field| field.is_array())
        .collect();
    check_prompt_copies(ids, &fields, n)?;
    generate["sampling_params"]["n"] = 1.into();
    generate["input_ids"] = Value::Array(vec![generate["input_ids"].take(); n]);
    // Python's parallel sampling repeats the prompt's list-form fields with it,
    // and a rid list names the one prompt.
    for key in PROMPT_LIST_FIELDS {
        if let Some(Value::Array(items)) = generate.get_mut(key) {
            *items = items
                .iter()
                .cycle()
                .take(items.len() * n)
                .cloned()
                .collect();
        }
    }
    if let Some(Value::Array(rids)) = generate.get_mut("rid")
        && rids.len() == 1
    {
        generate["rid"] = rids.remove(0);
    }
    Ok(())
}

/// Python's `/generate` streams a scheduler abort as a frame whose
/// `finish_reason` carries its status, which its chat layer answers as an error event.
fn python_error_frame(error: &CoreError, index: Option<u32>) -> String {
    let CoreError::RuntimeRejected {
        message,
        legacy_http_status,
        ..
    } = error
    else {
        return serde_json::to_string(&error.stream_error(index))
            .expect("api.v1 types serialize to JSON");
    };
    let finish_reason = serde_json::json!({
        "type": "abort",
        "message": message,
        "status_code": legacy_http_status,
    });
    serde_json::json!({
        "text": "",
        "index": index,
        "meta_info": {"finish_reason": finish_reason},
    })
    .to_string()
}

/// `OpenAIServingBase.create_error_response`: a 400 is a `BadRequestError`;
/// any other status is an `HTTPException`, typed by its status code.
fn error_response(status: StatusCode, message: &str) -> Response {
    let err_type = match status {
        StatusCode::BAD_REQUEST => "BadRequestError".to_owned(),
        _ => status.as_u16().to_string(),
    };
    typed_error_response(status, &err_type, message)
}

/// `handle_request`'s answer to a call that failed before its first frame: a
/// scheduler abort is the `HTTPException` the tokenizer manager raises, while a
/// failure of this server's own is Python's generic exception.
fn call_error_response(error: &CoreError) -> Response {
    let status = error.http_status();
    match error {
        CoreError::RuntimeRejected { .. } => error_response(status, &error.to_string()),
        _ if status == StatusCode::INTERNAL_SERVER_ERROR => typed_error_response(
            status,
            "InternalServerError",
            &format!("Internal server error: {error}"),
        ),
        _ => error_response(status, &error.to_string()),
    }
}

fn typed_error_response(status: StatusCode, err_type: &str, message: &str) -> Response {
    let code = status.as_u16();
    let error = serde_json::json!({
        "object": "error",
        "message": message,
        "type": err_type,
        "param": null,
        "code": code,
    });
    (status, axum::Json(error)).into_response()
}

fn reply_response(reply: Reply) -> Response {
    let status = StatusCode::from_u16(reply.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, [(CONTENT_TYPE, "application/json")], reply.body).into_response()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use axum::Router;

    use super::super::test_utils::{
        answering_app_state_built, answering_app_state_with, answering_app_state_with_item,
        answering_app_state_with_request, body_json, checkpoint_formatter, chunk, oneshot,
        openai_request_log, post_json, sse_frames, with_cached_tokens,
    };
    use super::*;
    use crate::message::request::RequestKind;
    use crate::message::response::{ChunkEvent, ChunkExtras, ResponseItem};

    /// A byte-level word tokenizer's `tokenizer.json`; id 3 is `é`'s bytes.
    fn tokenizer_path() -> &'static str {
        static PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        PATH.get_or_init(|| {
            let dir = std::env::temp_dir().join(format!("lowered-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let vocab = json!({"[UNK]": 0, "!": 1, "#": 2, "Ã©": 3});
            let model = json!({"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"});
            let config = json!({"model": model, "pre_tokenizer": {"type": "Whitespace"},
                "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}});
            let path = dir.join("tokenizer.json");
            std::fs::write(&path, config.to_string()).unwrap();
            path.to_string_lossy().into_owned()
        })
    }

    /// The mocked core ignores the prompt ids.
    fn tokenizer() -> Tokenizer {
        Tokenizer::from_file(tokenizer_path()).unwrap()
    }

    async fn chat(body: Value) -> Value {
        let app = lowered_state(|rid| chunk(rid, "17*23</think>391", true));
        body_json(post_json(app, "/v1/chat/completions", body).await).await
    }

    fn lowered_state(answer: impl Fn(&str) -> ResponseItem + Send + 'static) -> Router {
        lowered_state_with(ServerArgs::default(), answer)
    }

    fn lowered_state_with(
        args: ServerArgs,
        answer: impl Fn(&str) -> ResponseItem + Send + 'static,
    ) -> Router {
        lowered_state_logged(args, answer, None)
    }

    fn lowered_state_logged(
        args: ServerArgs,
        answer: impl Fn(&str) -> ResponseItem + Send + 'static,
        request_log: Option<Arc<crate::api_server::core::RequestLog>>,
    ) -> Router {
        let args = ServerArgs {
            served_model_name: "model".into(),
            reasoning_parser: Some("deepseek-v41".into()),
            ..args
        };
        let tokenizer_json = std::fs::read_to_string(tokenizer_path()).unwrap();
        let formatter = ChatFormatter::deepseek_v4(true, Some(&tokenizer_json)).unwrap();
        let state = answering_app_state_built(
            Arc::new(args),
            formatter,
            Some(tokenizer()),
            move |request| answer(request.rid.as_str()),
            request_log,
        );
        super::super::routes().with_state(state)
    }

    /// A chat body the lowerer declines over `fields` is the typed handler's
    /// 400 with `message`. Unary whether or not the request asked to stream,
    /// as Python answers a failure before the first chunk.
    async fn assert_lowered_refuses(fields: Value, message: &str) {
        let log = openai_request_log();
        let submissions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = submissions.clone();
        let app = lowered_state_logged(
            ServerArgs::default(),
            move |rid| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                chunk(rid, "ok", true)
            },
            Some(log.clone()),
        );
        for stream in [false, true] {
            let mut body = json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": stream,
            });
            for (key, value) in fields.as_object().unwrap() {
                body[key] = value.clone();
            }
            let response = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(response.headers()["content-type"], "application/json");
            let value = body_json(response).await;
            assert_eq!(
                value,
                super::super::error_payload(StatusCode::BAD_REQUEST, message),
                "{body}"
            );
            assert!(log.logged_lines().is_empty(), "{body}");
            assert_eq!(
                submissions.load(std::sync::atomic::Ordering::Relaxed),
                0,
                "{body}"
            );
        }
    }

    /// Raw fallback keeps Python's bounds ahead of model and message checks.
    #[tokio::test]
    async fn raw_n_fallback_preserves_errors_and_ordering() {
        let log = openai_request_log();
        let submissions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = submissions.clone();
        let app = lowered_state_logged(
            ServerArgs::default(),
            move |rid| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                chunk(rid, "ok", true)
            },
            Some(log.clone()),
        );
        for (n, message) in [
            ("null", "n must be an integer"),
            ("0", "n must be at least 1"),
            ("129", "n must be at most 128"),
            ("256", "n must be at most 128"),
            ("9223372036854775807", "n must be at most 128"),
            ("200.0", "n must be at most 128"),
            ("100000000000000000000", "n must be at most 128"),
            ("-100000000000000000000", "n must be at least 1"),
        ] {
            for stream in [false, true] {
                // Valid messages exercise lowering; invalid messages compete with `n`.
                for (model, messages) in [
                    ("model", json!([{"role": "user", "content": "hi"}])),
                    ("model:adapter", json!([])),
                ] {
                    let body = format!(
                        r#"{{"model":"{model}","messages":{messages},"n":{n},"stream":{stream}}}"#
                    );
                    let request = axum::http::Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(axum::body::Body::from(body.clone()))
                        .unwrap();
                    let response = oneshot(app.clone(), request).await;
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
                    assert_eq!(response.headers()["content-type"], "application/json");
                    assert_eq!(
                        body_json(response).await,
                        super::super::error_payload(StatusCode::BAD_REQUEST, message),
                        "{body}"
                    );
                    assert!(log.logged_lines().is_empty(), "{body}");
                    assert_eq!(
                        submissions.load(std::sync::atomic::Ordering::Relaxed),
                        0,
                        "{body}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn valid_n_choices_use_the_lowerer() {
        let app = lowered_state(|rid| chunk(rid, "ok", true));
        for n in [None, Some(1), Some(128)] {
            for stream in [false, true] {
                let mut body = json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": stream,
                    "stream_options": {"include_usage": true},
                });
                if let Some(n) = n {
                    body["n"] = json!(n);
                }
                let response = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                assert_eq!(response.status(), StatusCode::OK, "{body}");
                let replies = if stream {
                    sse_frames(response).await
                } else {
                    vec![body_json(response).await]
                };
                let choices: std::collections::BTreeSet<_> = replies
                    .iter()
                    .filter_map(|reply| reply["choices"].as_array())
                    .flatten()
                    .map(|choice| choice["index"].as_u64().unwrap())
                    .collect();
                assert_eq!(choices, (0..n.unwrap_or(1)).collect(), "{body}");
                // The processor includes reasoning token usage, unlike the typed handler.
                assert!(
                    replies
                        .iter()
                        .any(|reply| reply["usage"].get("reasoning_tokens").is_some()),
                    "{body}: {replies:?}"
                );
            }
        }
    }

    /// The copies of a prompt are bounded before any is made: a long prompt
    /// under an `n` the request models allow is a 400, not an allocation.
    #[test]
    fn prompt_copies_are_bounded_before_copying() {
        let mut generate = json!({
            "input_ids": vec![1; 100_000],
            "sampling_params": {"n": 128},
        });
        let error = copy_prompt_per_choice(&mut generate)
            .unwrap_err()
            .to_string();
        assert!(error.contains("byte limit"), "{error}");
        assert_eq!(generate["input_ids"].as_array().unwrap().len(), 100_000);
        assert_eq!(generate["sampling_params"]["n"], 128);
    }

    /// `SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ` bounds `n` below `OPENAI_MAX_N` on
    /// every OpenAI route, as Python's `validate_n` does. The cap is read once
    /// per process, so the check runs alone in a child test process.
    #[test]
    fn batch_cap_bounds_n_on_every_route() {
        for cap in [4, 0, -1] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "api_server::http::openai::lowered::tests::batch_cap_child",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env(BATCH_CAP_CHILD_ENV, "1")
                .env("SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ", cap.to_string())
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "cap={cap}: {log}\n{stderr}");
            assert!(
                log.contains("1 passed"),
                "the child test did not run: cap={cap}: {log}"
            );
        }
    }

    const BATCH_CAP_CHILD_ENV: &str = "SGLANG_TEST_OPENAI_BATCH_CAP_CHILD";

    #[tokio::test]
    #[ignore = "run by batch_cap_bounds_n_on_every_route in its own process"]
    async fn batch_cap_child() {
        // An early return would print "1 passed" without checking anything.
        assert!(
            std::env::var_os(BATCH_CAP_CHILD_ENV).is_some(),
            "run by batch_cap_bounds_n_on_every_route, which sets {BATCH_CAP_CHILD_ENV}"
        );
        let cap: i64 = std::env::var("SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ")
            .unwrap()
            .parse()
            .unwrap();
        let log = openai_request_log();
        let submissions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = submissions.clone();
        let formatter = sglang_processor::load_chat_formatter(None, None, None, Some("chatml"));
        let args = Arc::new(ServerArgs {
            served_model_name: "model".into(),
            ..Default::default()
        });
        let typed = answering_app_state_built(
            args,
            formatter.unwrap(),
            None,
            move |request| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                chunk(request.rid.as_str(), "ok", true)
            },
            Some(log.clone()),
        );
        let typed = super::super::routes().with_state(typed);
        let count = submissions.clone();
        let lowered = lowered_state_logged(
            ServerArgs::default(),
            move |rid| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                chunk(rid, "ok", true)
            },
            Some(log.clone()),
        );
        let messages = json!([{"role": "user", "content": "hi"}]);
        for (route, app, path, body) in [
            (
                "chat",
                &typed,
                "/v1/chat/completions",
                json!({"messages": messages}),
            ),
            (
                "completions",
                &typed,
                "/v1/completions",
                json!({"prompt": "hi"}),
            ),
            (
                "lowered chat",
                &lowered,
                "/v1/chat/completions",
                json!({"messages": messages}),
            ),
        ] {
            let mut body = body;
            body["model"] = json!("model");
            if cap != 0 {
                let n = if cap < 0 { 5 } else { 4 };
                body["n"] = json!(n);
                let before = submissions.load(std::sync::atomic::Ordering::Relaxed);
                let response = post_json(app.clone(), path, body.clone()).await;
                assert_eq!(response.status(), StatusCode::OK, "{route} cap={cap}");
                assert_eq!(
                    body_json(response).await["choices"]
                        .as_array()
                        .unwrap()
                        .len(),
                    n
                );
                assert_eq!(
                    submissions.load(std::sync::atomic::Ordering::Relaxed),
                    before + n
                );
                log.logged_lines();
                if cap < 0 {
                    continue;
                }
                body["n"] = json!(5);
                // Copying this list for five choices would exceed the copy budget.
                if route == "lowered chat" {
                    body["cache_salt"] = json!(["s".repeat(1_700_000)]);
                }
            }
            let n = if cap == 0 { 1 } else { 5 };
            let message = format!("n must be an integer in [1, {cap}], got {n}.");
            for stream in [false, true] {
                body["stream"] = json!(stream);
                let before = submissions.load(std::sync::atomic::Ordering::Relaxed);
                let response = post_json(app.clone(), path, body.clone()).await;
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{route} cap={cap}"
                );
                assert_eq!(response.headers()["content-type"], "application/json");
                let nested = super::super::error_payload(StatusCode::BAD_REQUEST, &message);
                let expected = if route == "lowered chat" {
                    &nested["error"]
                } else {
                    &nested
                };
                assert_eq!(&body_json(response).await, expected, "{route} cap={cap}");
                assert_eq!(
                    submissions.load(std::sync::atomic::Ordering::Relaxed),
                    before
                );
                let lines = log.logged_lines();
                assert_eq!(lines.len(), 1, "{route} cap={cap}: {lines:?}");
                assert!(lines[0].starts_with("Receive OpenAI: "), "{lines:?}");
            }
        }
    }

    /// A negative output limit or `top_logprobs`, which Python's request model
    /// refuses, is left to the typed handler, which refuses it.
    #[tokio::test]
    async fn negative_limits_are_refused_by_the_typed_handler() {
        let prefix = "Failed to deserialize the JSON body into the target type: ";
        for (limits, error) in [
            (
                json!({"max_tokens": -1, "max_completion_tokens": 0}),
                "invalid value: integer `-1`, expected u32",
            ),
            (
                json!({"max_tokens": -5, "max_completion_tokens": 3}),
                "invalid value: integer `-5`, expected u32",
            ),
            (
                json!({"top_logprobs": -1}),
                "invalid value: integer `-1`, expected u8",
            ),
        ] {
            assert_lowered_refuses(limits, &format!("{prefix}{error}")).await;
        }
    }

    /// An explicit zero output limit, which `max_completion_tokens` sets over
    /// `max_tokens`, reaches the engine: no tokens and a `length` finish.
    #[tokio::test]
    async fn zero_output_limit_reaches_the_engine() {
        let formatter = checkpoint_formatter(&json!({}), "{{ messages[0].content }}");
        let args = ServerArgs {
            served_model_name: "model".into(),
            ..Default::default()
        };
        // Generates the limit's tokens, or 16 when unlimited.
        let state = answering_app_state_with_request(
            Arc::new(args),
            formatter,
            Some(tokenizer()),
            |request| {
                let RequestKind::Generate(generation) = &request.kind else {
                    unreachable!("chat submits generations");
                };
                let tokens = generation.sampling_params.max_new_tokens.unwrap_or(16) as usize;
                let length = json!({"type": "length", "length": tokens});
                ResponseItem::Done(ChunkEvent {
                    rid: request.rid.as_str().into(),
                    text: "!".repeat(tokens),
                    token_ids: vec![1; tokens],
                    prompt_tokens: 5,
                    completion_tokens: tokens as u64,
                    finish_reason: Some(serde_json::from_value(length).unwrap()),
                    ..Default::default()
                })
            },
        );
        let app = super::super::routes().with_state(state);
        // A zero `max_completion_tokens` over a non-zero `max_tokens`, and the
        // non-zero one the other way round: a limit that is served, not ignored.
        let cases = [
            json!({"max_tokens": 5, "max_completion_tokens": 0}),
            json!({"max_tokens": 0, "max_completion_tokens": 2}),
        ];
        let mut replies = Vec::new();
        for limits in &cases {
            let mut body =
                json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]});
            for (key, value) in limits.as_object().unwrap() {
                body[key] = value.clone();
            }
            let value = body_json(post_json(app.clone(), "/v1/chat/completions", body).await).await;
            // Served by the processor, which reports reasoning tokens.
            assert!(value["usage"].get("reasoning_tokens").is_some(), "{value}");
            let choice = &value["choices"][0];
            replies.push(json!([
                choice["message"]["content"],
                choice["finish_reason"],
                value["usage"]["completion_tokens"],
            ]));
        }
        let expected = [json!(["", "length", 0]), json!(["!!", "length", 2])];
        assert_eq!(replies, expected, "{cases:?}");

        // Streamed: no content, one `length` finish, and no completion tokens.
        let body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 0,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), StatusCode::OK);
        let chunks = sse_frames(response).await;
        let choices: Vec<&Value> = chunks
            .iter()
            .flat_map(|chunk| chunk["choices"].as_array().unwrap())
            .collect();
        let content: String = choices
            .iter()
            .filter_map(|choice| choice["delta"]["content"].as_str())
            .collect();
        assert_eq!(content, "", "{chunks:?}");
        let finishes: Vec<&Value> = choices
            .iter()
            .map(|choice| &choice["finish_reason"])
            .filter(|finish| !finish.is_null())
            .collect();
        assert_eq!(finishes, ["length"], "{chunks:?}");
        let usage = chunks
            .iter()
            .find_map(|chunk| chunk.get("usage").filter(|usage| !usage.is_null()))
            .unwrap_or_else(|| panic!("no usage chunk: {chunks:?}"));
        assert_eq!(usage["completion_tokens"], 0, "{chunks:?}");
    }

    /// Chat lowers to the native request, so it refuses what `/generate`
    /// refuses: a custom logit processor Python would run, but not an empty
    /// name, which Python reads as none.
    #[tokio::test]
    async fn chat_refuses_a_custom_logit_processor() {
        for (processor, status) in [("", StatusCode::OK), ("cls", StatusCode::BAD_REQUEST)] {
            let app = lowered_state(|rid| chunk(rid, "ok", true));
            let body = json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
                "custom_logit_processor": processor,
            });
            let response = post_json(app, "/v1/chat/completions", body).await;
            assert_eq!(response.status(), status, "{processor:?}");
            if status == StatusCode::BAD_REQUEST {
                let value = body_json(response).await;
                assert_eq!(
                    value["message"],
                    "custom_logit_processor is not supported by the Rust server"
                );
            }
        }
    }

    /// With `n` choices, a prompt's one-element lists cover every choice, as
    /// Python's parallel sampling repeats them.
    #[tokio::test]
    async fn n_choices_repeat_the_prompts_list_fields() {
        let app = lowered_state(|rid| chunk(rid, "ok", true));
        let body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
            "rid": ["x"],
            "bootstrap_host": ["h"],
            "bootstrap_room": [5],
        });
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), StatusCode::OK);
        let value = body_json(response).await;
        assert_eq!(value["choices"].as_array().unwrap().len(), 2);
    }

    /// A large list field counts toward the copy budget, so `n` choices cannot
    /// clone it past the limit.
    #[tokio::test]
    async fn n_choices_bound_the_copied_list_fields() {
        let app = lowered_state(|rid| chunk(rid, "ok", true));
        let body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 128,
            "cache_salt": ["s".repeat(1 << 20)],
        });
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value = body_json(response).await;
        let message = value["message"].as_str().unwrap();
        assert!(message.contains("byte limit"), "{message}");
    }

    /// A scheduler abort in a stream, whatever its status, is Python's error
    /// event under that status, then the stream's end, not a unary 400.
    #[tokio::test]
    async fn streamed_abort_keeps_its_status() {
        for (status, name) in [
            (503, "SERVICE_UNAVAILABLE"),
            (400, "BAD_REQUEST"),
            (412, "PRECONDITION_FAILED"),
        ] {
            let app = lowered_state(move |rid| {
                let mut item = chunk(rid, "", true);
                let ResponseItem::Done(output) = &mut item else {
                    unreachable!()
                };
                let abort = json!({"type": "abort", "message": "aborted", "status_code": status});
                output.finish_reason = Some(serde_json::from_value(abort).unwrap());
                item
            });
            let messages = json!([{"role": "user", "content": "hi"}]);
            let body = json!({"model": "model", "messages": messages, "stream": true});
            let response = post_json(app, "/v1/chat/completions", body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.headers()[CONTENT_TYPE],
                "text/event-stream; charset=utf-8"
            );
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
                .await
                .unwrap();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            let error: Value = text
                .split("\n\n")
                .filter_map(|event| event.strip_prefix("data: "))
                .find_map(|data| {
                    serde_json::from_str::<Value>(data)
                        .ok()?
                        .get("error")
                        .cloned()
                })
                .unwrap_or_else(|| panic!("no error event: {text}"));
            assert_eq!(
                (error["type"].as_str(), error["code"].as_u64()),
                (Some(name), Some(status))
            );
            assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
        }
    }

    /// The router's override headers reach the request, as they reach
    /// Python's `adapted_request`.
    #[tokio::test]
    async fn override_headers_reach_the_request() {
        let args = ServerArgs {
            enable_request_header_overrides: true,
            ..Default::default()
        };
        let app = lowered_state_with(args, |rid| chunk(rid, "ok", true));
        let body = json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]});
        let post = |header: &str, value: &str| {
            let request = axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .header(header, value)
                .body(Body::from(body.to_string()))
                .unwrap();
            oneshot(app.clone(), request)
        };
        let response = post("x-override-rid", "routed").await;
        assert_eq!(body_json(response).await["id"], "routed");
        let response = post("x-override-priority", "high").await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        // `HTTPException(400)`, typed by its status.
        assert_eq!(body_json(response).await["type"], "400");
    }

    /// A chat app whose generation requests record the prefill receipt they
    /// carry, as the frontend metrics read it.
    fn capturing_app(
        args: ServerArgs,
        formatter: ChatFormatter,
        tokenizer: Option<Tokenizer>,
    ) -> (Router, Arc<std::sync::Mutex<Vec<Option<f64>>>>) {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = seen.clone();
        let state = answering_app_state_with_request(
            Arc::new(args),
            formatter,
            tokenizer,
            move |request| {
                let RequestKind::Generate(generation) = &request.kind else {
                    unreachable!("test routes submit generations");
                };
                captured
                    .lock()
                    .unwrap()
                    .push(generation.prefill_received_ts);
                chunk(request.rid.as_str(), "ok", true)
            },
        );
        (super::super::routes().with_state(state), seen)
    }

    /// The PD prefill receipt reaches the lowered request for its TTFT, and a
    /// malformed value is Python's 400 (`apply_header_overrides`).
    #[tokio::test]
    async fn pd_prefill_receipt_reaches_the_lowered_request() {
        let tokenizer_json = std::fs::read_to_string(tokenizer_path()).unwrap();
        let state_args = |enabled| ServerArgs {
            served_model_name: "model".into(),
            reasoning_parser: Some("deepseek-v41".into()),
            enable_request_header_overrides: enabled,
            ..Default::default()
        };
        let body = json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]});
        let post = |app: Router, header: &str| {
            let request = axum::http::Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-override-pd-prefill-received-ts", header)
                .body(Body::from(body.to_string()))
                .unwrap();
            async move { oneshot(app, request).await }
        };

        let formatter = ChatFormatter::deepseek_v4(true, Some(&tokenizer_json)).unwrap();
        let (app, seen) = capturing_app(state_args(true), formatter, Some(tokenizer()));
        for bad in ["yesterday", "nan", "inf"] {
            let response = post(app.clone(), bad).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{bad}");
            let value = body_json(response).await;
            assert_eq!(value["type"], "400", "{bad}: {value}");
            assert!(
                value["message"]
                    .as_str()
                    .unwrap()
                    .contains("x-override-pd-prefill-received-ts"),
                "{bad}: {value}"
            );
        }
        assert!(
            seen.lock().unwrap().is_empty(),
            "rejected requests submit nothing"
        );
        assert_eq!(post(app, "1700000000.5").await.status(), StatusCode::OK);
        assert_eq!(seen.lock().unwrap().as_slice(), [Some(1700000000.5)]);

        // With the overrides disabled the header is ignored, as in Python.
        let formatter = ChatFormatter::deepseek_v4(true, Some(&tokenizer_json)).unwrap();
        let (app, seen) = capturing_app(state_args(false), formatter, Some(tokenizer()));
        assert_eq!(post(app, "nan").await.status(), StatusCode::OK);
        assert_eq!(seen.lock().unwrap().as_slice(), [None]);
    }

    /// The typed fallback (legacy templates) and `/v1/completions` carry the
    /// receipt too: `submit_generation` reads it for every typed request.
    #[tokio::test]
    async fn pd_prefill_receipt_reaches_typed_chat_and_completions() {
        for (path, body) in [
            (
                "/v1/chat/completions",
                json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/completions", json!({"model": "model", "prompt": "hi"})),
        ] {
            let args = ServerArgs {
                served_model_name: "model".into(),
                enable_request_header_overrides: true,
                ..Default::default()
            };
            let formatter =
                sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
            let (app, seen) = capturing_app(args, formatter, None);
            let post = |header: &str| {
                let request = axum::http::Request::post(path)
                    .header("content-type", "application/json")
                    .header("x-override-pd-prefill-received-ts", header)
                    .body(Body::from(body.to_string()))
                    .unwrap();
                let app = app.clone();
                async move { oneshot(app, request).await }
            };
            assert_eq!(
                post("1700000000.5").await.status(),
                StatusCode::OK,
                "{path}"
            );
            assert_eq!(
                seen.lock().unwrap().as_slice(),
                [Some(1700000000.5)],
                "{path}"
            );
            seen.lock().unwrap().clear();
            assert_eq!(
                post("yesterday").await.status(),
                StatusCode::BAD_REQUEST,
                "{path}"
            );
            assert!(seen.lock().unwrap().is_empty(), "{path}");
        }
    }

    /// A failed choice answers at once, without waiting on an unfinished sibling.
    #[tokio::test]
    async fn failed_choice_does_not_wait_for_siblings() {
        let answered = std::sync::atomic::AtomicUsize::new(0);
        let app = lowered_state(move |rid| {
            match answered.fetch_add(1, std::sync::atomic::Ordering::Relaxed) {
                0 => ResponseItem::Error(Error::Internal("boom".into())),
                _ => chunk(rid, "still going", false),
            }
        });
        let body =
            json!({"model": "model", "messages": [{"role": "user", "content": "hi"}], "n": 2});
        let response = post_json(app, "/v1/chat/completions", body);
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), response)
            .await
            .expect("answered");
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    /// This server's own failure answers as Python's generic exception does.
    #[tokio::test]
    async fn failed_choice_keeps_its_status() {
        let body = json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]});
        let app = lowered_state(|_| ResponseItem::Error(Error::Internal("boom".into())));
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let value = body_json(response).await;
        assert_eq!(
            (value["type"].as_str(), value["code"].as_u64()),
            (Some("InternalServerError"), Some(500))
        );
        let message = value["message"].as_str().unwrap();
        assert!(
            message.starts_with("Internal server error: ") && message.contains("boom"),
            "{value}"
        );
    }

    /// A streamed failure before the first frame keeps its status too, typed
    /// as Python's generic exception.
    #[tokio::test]
    async fn failed_stream_keeps_its_status() {
        let body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
        });
        let app = lowered_state(|_| ResponseItem::Error(Error::Internal("boom".into())));
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let value = body_json(response).await;
        assert_eq!(
            (value["type"].as_str(), value["code"].as_u64()),
            (Some("InternalServerError"), Some(500))
        );
        let message = value["message"].as_str().unwrap();
        assert!(message.starts_with("Internal server error: "), "{value}");
    }

    /// A template's detected toggle decides reasoning before the parser's
    /// default: one off by default answers in `content`.
    #[tokio::test]
    async fn detected_template_toggle_decides_reasoning() {
        let template = "{%- set enable_thinking = enable_thinking | default(false) -%}\
            {% for m in messages %}{{ m.content }}{% endfor %}";
        let formatter = checkpoint_formatter(&json!({}), template);
        let args = ServerArgs {
            served_model_name: "model".into(),
            reasoning_parser: Some("qwen3".into()),
            ..Default::default()
        };
        let state =
            answering_app_state_with_item(Arc::new(args), formatter, Some(tokenizer()), |rid| {
                chunk(rid, "Hello!", true)
            });
        let app = super::super::routes().with_state(state);
        let body = json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]});
        let value = body_json(post_json(app, "/v1/chat/completions", body).await).await;
        let message = &value["choices"][0]["message"];
        assert_eq!(message["content"], "Hello!");
        assert!(message["reasoning_content"].is_null(), "{value}");
    }

    /// Logprobs are served by the processor: a partial character's `bytes`
    /// are its byte-level token's, as on Python, not the replacement text's.
    #[tokio::test]
    async fn processor_serves_logprobs() {
        let args = ServerArgs {
            tokenizer_path: tokenizer_path().into(),
            ..Default::default()
        };
        let app = lowered_state_with(args, |rid| {
            let mut item = chunk(rid, "\u{FFFD}", true);
            let ResponseItem::Done(output) = &mut item else {
                unreachable!()
            };
            output.extras = Some(Box::new(ChunkExtras {
                out_lp_val: vec![-0.25],
                out_lp_idx: vec![3],
                out_lp_txt: vec!["\u{FFFD}".into()],
                out_top_val: vec![-0.25, -2.0],
                out_top_idx: vec![3, 1],
                out_top_lens: vec![2],
                out_top_txt: vec!["\u{FFFD}".into(), "!".into()],
                ..Default::default()
            }));
            item
        });
        let messages = json!([{"role": "user", "content": "hi"}]);
        let body =
            json!({"model": "model", "messages": messages, "logprobs": true, "top_logprobs": 2});
        let value = body_json(post_json(app, "/v1/chat/completions", body).await).await;
        let token = &value["choices"][0]["logprobs"]["content"][0];
        assert_eq!(token["token"], "\u{FFFD}");
        assert_eq!(token["logprob"], -0.25);
        assert_eq!(token["bytes"], json!([0xC3, 0xA9]));
        assert_eq!(token["top_logprobs"][1]["token"], "!");
        assert_eq!(token["top_logprobs"][1]["bytes"], json!([b'!']));
        assert!(value["usage"].get("reasoning_tokens").is_some());

        // Streamed, cumulative or incremental.
        for incremental in [false, true] {
            let args = ServerArgs {
                tokenizer_path: tokenizer_path().into(),
                incremental_streaming_output: incremental,
                ..Default::default()
            };
            let app = lowered_state_with(args, |rid| {
                let mut item = chunk(rid, "!", true);
                if let ResponseItem::Done(output) = &mut item {
                    output.extras = Some(Box::new(ChunkExtras {
                        out_lp_val: vec![-0.5],
                        out_lp_idx: vec![1],
                        out_lp_txt: vec!["!".into()],
                        ..Default::default()
                    }));
                }
                item
            });
            let body =
                json!({"model": "model", "messages": messages, "logprobs": true, "stream": true});
            let response = post_json(app, "/v1/chat/completions", body).await;
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
                .await
                .unwrap();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(text.contains(r#""logprob":-0.5"#), "{text}");
        }
    }

    /// `--enable-cache-report` reports the prompt's cached tokens, unary and
    /// streamed, and a zero count rather than none, as Python does.
    #[tokio::test]
    async fn cache_report_reports_cached_tokens() {
        let messages = json!([{"role": "user", "content": "hi"}]);
        for enable_cache_report in [false, true] {
            for cached in [0, 3] {
                let args = ServerArgs {
                    enable_cache_report,
                    ..Default::default()
                };
                let app = lowered_state_with(args, move |rid| {
                    with_cached_tokens(chunk(rid, "ok", true), cached)
                });
                let expected = enable_cache_report.then(|| json!({"cached_tokens": cached}));
                let body = json!({"model": "model", "messages": messages});
                let value =
                    body_json(post_json(app.clone(), "/v1/chat/completions", body).await).await;
                let details = Some(value["usage"]["prompt_tokens_details"].clone())
                    .filter(|details| !details.is_null());
                assert_eq!(details, expected, "unary: {value}");

                let body = json!({
                    "model": "model",
                    "messages": messages,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                });
                let response = post_json(app, "/v1/chat/completions", body).await;
                let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
                    .await
                    .unwrap();
                let text = String::from_utf8(bytes.to_vec()).unwrap();
                let usage = text
                    .split("\n\n")
                    .filter_map(|event| event.strip_prefix("data: "))
                    .filter_map(|data| serde_json::from_str::<Value>(data).ok())
                    .find_map(|chunk| chunk.get("usage").filter(|u| !u.is_null()).cloned())
                    .unwrap_or_else(|| panic!("no usage chunk: {text}"));
                let details = Some(usage["prompt_tokens_details"].clone())
                    .filter(|details| !details.is_null());
                assert_eq!(details, expected, "streamed: {text}");
            }
        }
    }

    /// A served name with a colon, requested exactly, is not a LoRA adapter.
    #[tokio::test]
    async fn served_name_with_a_colon_is_the_base_model() {
        let args = ServerArgs {
            served_model_name: "model:tag".into(),
            ..Default::default()
        };
        let formatter = checkpoint_formatter(&json!({}), "{{ messages[0].content }}");
        let state = answering_app_state_with(Arc::new(args), formatter, Some(tokenizer()), "ok");
        let app = super::super::routes().with_state(state);
        let body = json!({"model": "model:tag", "messages": [{"role": "user", "content": "hi"}]});
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// A template without a detected reasoning toggle reasons by the parser's
    /// default: Qwen3's thinks unless `enable_thinking` is false.
    #[tokio::test]
    async fn undetected_template_reasons_by_the_parser_default() {
        let template = "{% for m in messages %}{{ m.content }}{% endfor %}<think>\n";
        let formatter = checkpoint_formatter(&json!({}), template);
        let args = ServerArgs {
            served_model_name: "model".into(),
            reasoning_parser: Some("qwen3".into()),
            ..Default::default()
        };
        let state =
            answering_app_state_with_item(Arc::new(args), formatter, Some(tokenizer()), |rid| {
                chunk(rid, "work</think>answer", true)
            });
        let app = super::super::routes().with_state(state);
        let body = json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]});
        let value = body_json(post_json(app, "/v1/chat/completions", body).await).await;
        let message = &value["choices"][0]["message"];
        assert_eq!(
            (
                message["reasoning_content"].as_str(),
                message["content"].as_str()
            ),
            (Some("work"), Some("answer"))
        );
    }

    /// `/tokenize` takes what chat takes, such as a mixed-case role Dynamo's
    /// typed request rejects, and returns the ids chat would send.
    #[tokio::test]
    async fn tokenize_takes_what_chat_takes() {
        let app = lowered_state(|rid| chunk(rid, "ok", true));
        let messages =
            json!([{"role": "System", "content": "Be brief."}, {"role": "user", "content": "hi"}]);
        let response = post_json(app, "/v1/tokenize", json!({"messages": messages})).await;
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// A request the processor does not reproduce reaches the typed handler.
    #[tokio::test]
    async fn required_tool_choice_falls_back() {
        let tool = json!({"type": "function", "function": {"name": "f", "parameters": {}}});
        let body = json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [tool],
            "tool_choice": "required"
        });
        let value = chat(body).await;
        assert_eq!(
            value["error"]["message"],
            "tool calls require --tool-call-parser"
        );
    }

    /// Launch defaults and request overrides must reach both rendering and response parsing.
    #[tokio::test]
    async fn processor_honors_server_thinking_defaults() {
        let args = ServerArgs {
            default_chat_template_kwargs: [("thinking".into(), Value::Bool(false))].into(),
            ..Default::default()
        };
        // recipe parses the mock's token id 1, which is `!`.
        let app = lowered_state_with(args, |rid| chunk(rid, "!", true));
        let body = json!({"model":"model", "messages":[{"role":"user","content":"Hi"}]});
        let value =
            body_json(post_json(app.clone(), "/v1/chat/completions", body.clone()).await).await;
        assert_eq!(value["choices"][0]["message"]["content"], "!");
        assert!(value["choices"][0]["message"]["reasoning_content"].is_null());
        let mut override_body = body;
        override_body["chat_template_kwargs"] = json!({"thinking":true});
        let value = body_json(post_json(app, "/v1/chat/completions", override_body).await).await;
        assert_eq!(value["choices"][0]["message"]["reasoning_content"], "!");
    }
}
