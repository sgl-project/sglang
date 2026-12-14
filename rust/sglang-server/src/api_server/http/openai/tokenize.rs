//! `/v1/tokenize` and `/v1/detokenize` (+ the unversioned aliases), Python's
//! `OpenAIServingTokenize` / `OpenAIServingDetokenize`: the same request and
//! response shapes and the same flat error body. Encoding runs on the
//! tokenizer pool and decoding on a detok shard, never on these I/O threads.

use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::post,
};
use futures::future::try_join_all;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sglang_processor::{
    ValidatedTokenizeChat, normalize_tokenize_chat_options, parse_chat_input_ids, pydantic_bool,
};

use super::super::auth::DeclaredRoute;
use super::chat::ChatRequest;
use super::template::{ChatFormatter, RenderedChat};
use super::{AppState, contains_media};
use crate::api_server::core::CoreError;
use crate::message::types::{OneOrMany, TokenIds};

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .declared_route("/v1/tokenize", post(tokenize))
        .declared_route("/tokenize", post(tokenize))
        .declared_route("/v1/detokenize", post(detokenize))
        .declared_route("/detokenize", post(detokenize))
}

fn default_true() -> bool {
    true
}

/// Python's `TokenizeRequest`. Unknown keys are kept for the chat-template
/// path, as its `extra="allow"` does.
#[derive(Deserialize)]
struct TokenizeBody {
    #[serde(default)]
    prompt: Option<OneOrMany<String>>,
    #[serde(default)]
    messages: Option<Value>,
    #[serde(default, deserialize_with = "present_bool")]
    add_special_tokens: Option<bool>,
    #[serde(default, deserialize_with = "optional_bool")]
    add_generation_prompt: Option<bool>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

fn present_bool<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<bool>, D::Error> {
    pydantic_bool(&Value::deserialize(deserializer)?)
        .map(Some)
        .map_err(serde::de::Error::custom)
}

fn optional_bool<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<bool>, D::Error> {
    Option::<Value>::deserialize(deserializer)?
        .map(|value| pydantic_bool(&value).map_err(serde::de::Error::custom))
        .transpose()
}

/// Python's `DetokenizeRequest`.
#[derive(Deserialize)]
struct DetokenizeBody {
    tokens: OneOrMany<TokenIds>,
    #[serde(default = "default_true")]
    skip_special_tokens: bool,
}

/// Python's `ErrorResponse`, which these endpoints return flat rather than
/// under an `error` key.
fn error_body(status: StatusCode, error_type: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "object": "error",
        "message": message.into(),
        "type": error_type,
        "param": null,
        "code": status.as_u16(),
    });
    (status, Json(body)).into_response()
}

/// A body that fails schema validation: what Python's
/// `validation_exception_handler` answers for a pydantic error.
fn invalid_body(message: impl Into<String>) -> Response {
    error_body(StatusCode::BAD_REQUEST, "Bad Request", message)
}

fn bad_request(message: impl Into<String>) -> Response {
    error_body(StatusCode::BAD_REQUEST, "BadRequestError", message)
}

/// A failed core operation: a rejected input is the client's 400, and a full
/// queue the 503 every other overloaded route answers (typed by its status,
/// as Python types an `HTTPException`); anything else is the 500 Python's
/// catch-all returns.
fn core_error(error: CoreError, operation: &str) -> Response {
    match error {
        CoreError::InvalidArgument(message) => bad_request(message),
        error @ CoreError::Overloaded(_) => {
            let status = error.http_status();
            error_body(status, status.as_str(), error.to_string())
        }
        other => error_body(
            StatusCode::INTERNAL_SERVER_ERROR,
            "InternalServerError",
            format!("Internal server error during {operation}: {other}"),
        ),
    }
}

async fn tokenize(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(rejection) => return invalid_body(rejection.body_text()),
    };
    let body: TokenizeBody = match serde_json::from_value(body) {
        Ok(body) => body,
        Err(error) => return invalid_body(error.to_string()),
    };
    let max_model_len = state.server_args.tokenizer_model_max_length;
    let one = |tokens: TokenIds| {
        json!({
            "tokens": tokens,
            "count": tokens.len(),
            "max_model_len": max_model_len,
        })
    };
    let (texts, add_special_tokens) = match (body.prompt, body.messages) {
        (Some(prompt), None) => (prompt, body.add_special_tokens.unwrap_or(true)),
        // Encoded as on the chat path (Python's `add_special_tokens=False`).
        (None, Some(messages)) => {
            let mut chat = chat_body(messages, body.rest);
            if let Err(error) = ChatFormatter::normalize_tokenize_effort(&mut chat) {
                return invalid_body(error.to_string());
            }
            if let Err(error) = normalize_tokenize_chat_options(&mut chat) {
                return invalid_body(error);
            }
            let input_ids = match parse_chat_input_ids(&chat["input_ids"]) {
                Ok(ids) => ids,
                Err(error) => return invalid_body(error),
            };
            if (input_ids.is_some() || body.add_generation_prompt.is_some())
                && !state.server_args.model_config.is_multimodal
                && contains_media(&chat["messages"])
            {
                return bad_request("Model only supports text input");
            }
            if let Some(tokens) = input_ids {
                let validation = if let Some(add_generation_prompt) = body.add_generation_prompt {
                    let Some(formatter) = &state.chat_formatter else {
                        return bad_request("this model has no usable chat template");
                    };
                    formatter.validate_chat_format(
                        &chat,
                        add_generation_prompt,
                        super::template::STANDALONE_PREPARE_OPTIONS,
                    )
                } else {
                    ChatFormatter::validate_chat_input(
                        &chat,
                        super::template::STANDALONE_PREPARE_OPTIONS,
                    )
                    .map(|_| ())
                };
                if let Err(error) = validation {
                    return bad_request(error.to_string());
                }
                if let Err(error) = ChatFormatter::validate_pretokenized_chat(
                    state.chat_formatter.as_ref(),
                    &chat,
                    state.server_args.model_config.model_type.as_deref(),
                    &state.server_args.default_chat_template_kwargs,
                    true,
                ) {
                    return bad_request(error.to_string());
                }
                // Python's chat preprocessing skips the template for supplied IDs.
                return Json(one(tokens)).into_response();
            }
            if let Some(add_generation_prompt) = body.add_generation_prompt {
                let Some(formatter) = &state.chat_formatter else {
                    return bad_request("this model has no usable chat template");
                };
                let add_special = body.add_special_tokens.unwrap_or(false);
                let rendered = match formatter.prepare_chat_format(
                    chat,
                    &state.server_args.default_chat_template_kwargs,
                    add_generation_prompt,
                    add_special,
                    super::template::STANDALONE_PREPARE_OPTIONS,
                ) {
                    Ok(rendered) => rendered,
                    Err(error) => return bad_request(error.to_string()),
                };
                return match state.core.tokenize_chat(rendered).await {
                    Ok(tokens) => Json(one(tokens)).into_response(),
                    Err(error) => core_error(error, "tokenization"),
                };
            }
            let chat =
                match ValidatedTokenizeChat::new(chat, super::template::STANDALONE_PREPARE_OPTIONS)
                {
                    Ok(chat) => chat,
                    Err(error) => return bad_request(error.to_string()),
                };
            let rendered = match render_chat_prompt(&state, chat) {
                Ok(rendered) => rendered,
                Err((error_type, message)) => {
                    return error_body(StatusCode::BAD_REQUEST, error_type, message);
                }
            };
            return match state.core.tokenize_chat(rendered).await {
                Ok(tokens) => Json(one(tokens)).into_response(),
                Err(error) => core_error(error, "tokenization"),
            };
        }
        _ => return invalid_body("Exactly one of 'prompt' or 'messages' must be provided."),
    };
    let response = match texts {
        OneOrMany::One(text) => match state.core.tokenize(text, add_special_tokens).await {
            Ok(tokens) => one(tokens),
            Err(error) => return core_error(error, "tokenization"),
        },
        OneOrMany::Many(texts) => {
            let calls = texts
                .into_iter()
                .map(|text| state.core.tokenize(text, add_special_tokens));
            match try_join_all(calls).await {
                Ok(tokens) => {
                    let count: Vec<usize> = tokens.iter().map(Vec::len).collect();
                    json!({ "tokens": tokens, "count": count, "max_model_len": max_model_len })
                }
                Err(error) => return core_error(error, "tokenization"),
            }
        }
    };
    Json(response).into_response()
}

/// The chat request for `messages`, like Python's
/// `TokenizeRequest.to_chat_completion_request`: every other tokenize field
/// except `prompt` and `add_special_tokens` carries over.
fn chat_body(messages: Value, mut fields: Map<String, Value>) -> Value {
    fields.insert("messages".into(), messages);
    // Python's `TokenizeRequest.model` default; the chat request requires one.
    fields
        .entry("model")
        .or_insert_with(|| Value::from("default"));
    Value::Object(fields)
}

/// Prepare the validated request with tokenize semantics. Use the existing
/// typed compatibility path only when the strict formatter declines.
fn render_chat_prompt(
    state: &AppState,
    chat: ValidatedTokenizeChat,
) -> Result<RenderedChat, (&'static str, String)> {
    const INVALID_BODY: &str = "Bad Request";
    const BAD_REQUEST: &str = "BadRequestError";
    if contains_media(&chat.body()["messages"]) {
        return Err((
            BAD_REQUEST,
            "image, audio, video, and file message content is not supported".into(),
        ));
    }
    let Some(formatter) = &state.chat_formatter else {
        return Err((BAD_REQUEST, "this model has no usable chat template".into()));
    };
    let defaults = &state.server_args.default_chat_template_kwargs;
    let is_multimodal = state.server_args.model_config.is_multimodal;
    let render_err = |error| (BAD_REQUEST, format!("chat template render failed: {error}"));
    super::template::render_or_compat(
        formatter,
        || chat.prepare(formatter, defaults, is_multimodal),
        || {
            let typed = ChatRequest::from_fields(chat.body(), chat.body())
                .map_err(|error| (INVALID_BODY, error.to_string()))?;
            chat.prepare_compat(formatter, &typed.request, defaults, is_multimodal)
                .map_err(render_err)
        },
        render_err,
    )
}

async fn detokenize(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(rejection) => return invalid_body(rejection.body_text()),
    };
    let body: DetokenizeBody = match serde_json::from_value(body) {
        Ok(body) => body,
        Err(error) => return invalid_body(error.to_string()),
    };
    let text = match body.tokens {
        // Python answers an empty list without decoding.
        OneOrMany::One(tokens) if tokens.is_empty() => Value::from(""),
        OneOrMany::One(tokens) => match state
            .core
            .detokenize(tokens, body.skip_special_tokens)
            .await
        {
            Ok(text) => Value::from(text),
            Err(error) => return core_error(error, "detokenization"),
        },
        OneOrMany::Many(lists) => {
            let calls = lists
                .into_iter()
                .map(|tokens| state.core.detokenize(tokens, body.skip_special_tokens));
            match try_join_all(calls).await {
                Ok(texts) => Value::from(texts),
                Err(error) => return core_error(error, "detokenization"),
            }
        }
    };
    Json(json!({ "text": text })).into_response()
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use serde_json::json;

    use super::super::test_utils::{body_json, post_json};
    use super::*;
    use crate::api_server::handlers::{CoreConfig, CoreHandle, CoreMetadata};
    use crate::message::config::ServerArgs;
    use crate::message::request::{RequestKind, TokenizeInput};
    use crate::message::response::ResponseItem;
    use crate::tokenizer_manager::wiring::TmEvent;

    /// A core whose runtime answers tokenize with `[0?, len(word)...]` (the 0
    /// standing in for an auto-added BOS) and detokenize with a description
    /// of what it was asked, so the tests see exactly what reached it.
    fn answering_state(
        chat_fixture: Option<(
            sglang_processor::ChatFormatter,
            Arc<sglang_processor::DynamoTokenizer>,
        )>,
    ) -> Arc<AppState> {
        let (formatter, tokenizer) = chat_fixture.unzip();
        let (intake_tx, intake_rx) = flume::unbounded::<TmEvent>();
        tokio::spawn(async move {
            while let Ok(TmEvent::Intake { request, admission }) = intake_rx.recv_async().await {
                assert!(admission.try_accept());
                let item = match &request.kind {
                    // What intake answers when the tokenizer pool is full.
                    RequestKind::Tokenize(TokenizeInput::Text { text, .. }) if text == "full" => {
                        ResponseItem::Error(crate::utils::error::Error::QueueFull(
                            crate::utils::error::QueueStage::Tokenizer,
                        ))
                    }
                    RequestKind::Tokenize(TokenizeInput::Text {
                        text,
                        add_special_tokens,
                    }) => {
                        let bos = add_special_tokens.then_some(0);
                        let words = text.split_whitespace().map(|w| w.len() as i64);
                        ResponseItem::TokenIds(bos.into_iter().chain(words).collect())
                    }
                    RequestKind::Tokenize(TokenizeInput::Chat(chat)) => {
                        let tokens = if let Some(tokenizer) = &tokenizer {
                            chat.encode(tokenizer.as_ref())
                                .unwrap()
                                .into_iter()
                                .map(i64::from)
                                .collect()
                        } else {
                            chat.as_ref()
                                .clone()
                                .into_text()
                                .split_whitespace()
                                .map(|word| word.len() as i64)
                                .collect()
                        };
                        ResponseItem::TokenIds(tokens)
                    }
                    RequestKind::Detokenize {
                        token_ids,
                        skip_special_tokens,
                    } => ResponseItem::Data(format!("{token_ids:?} {skip_special_tokens}").into()),
                    RequestKind::Generate(generate) => {
                        assert!(
                            generate
                                .input_ids
                                .as_ref()
                                .is_some_and(|ids| !ids.is_empty())
                        );
                        assert!(generate.chat_prompt.is_none());
                        super::super::test_utils::chunk(request.rid.as_str(), "ok", true)
                    }
                    _ => panic!("unexpected request kind"),
                };
                request.sink.try_send(item).unwrap();
            }
        });
        let server_args = Arc::new(ServerArgs {
            tokenizer_model_max_length: 131072,
            ..Default::default()
        });
        Arc::new(AppState {
            core: CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: CoreMetadata::from(server_args.as_ref()),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            generation_policy: crate::message::request::GenerationPolicy::from(
                server_args.as_ref(),
            ),
            server_args,
            chat_formatter: Some(formatter.unwrap_or_else(|| {
                sglang_processor::load_chat_formatter(
                    None,           /* config_file */
                    None,           /* model_path */
                    None,           /* model_type */
                    Some("chatml"), /* chat_template_arg */
                )
                .unwrap()
            })),
            generate_hook: None,
            generate_body_hook: None,
            openai_chat: None,
        })
    }

    async fn call(path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let app = routes().with_state(answering_state(None));
        let response = post_json(app, path, body).await;
        (response.status(), body_json(response).await)
    }

    #[tokio::test]
    async fn tokenize_returns_python_response_shape() {
        for path in ["/v1/tokenize", "/tokenize"] {
            let (status, body) = call(path, json!({"model": "m", "prompt": "a bcd"})).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(
                body.to_string(),
                r#"{"tokens":[0,1,3],"count":3,"max_model_len":131072}"#
            );
        }
        let (_, body) = call(
            "/v1/tokenize",
            json!({"prompt": ["a", "bb cc"], "add_special_tokens": false}),
        )
        .await;
        assert_eq!(body["tokens"], json!([[1], [2, 2]]));
        assert_eq!(body["count"], json!([1, 2]));
        let (_, body) = call("/v1/tokenize", json!({"prompt": []})).await;
        assert_eq!((&body["tokens"], &body["count"]), (&json!([]), &json!([])));

        // `messages` render through the chat template, whose output keeps
        // its own specials: encoded without auto-added ones.
        let (status, body) = call(
            "/v1/tokenize",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_ne!(body["tokens"][0], 0, "no auto BOS on a rendered template");
        assert_eq!(body["count"], body["tokens"].as_array().unwrap().len());
    }

    #[tokio::test]
    async fn chat_tokenize_formats_and_encodes_with_the_shared_processor() {
        use sha2::{Digest, Sha256};

        use super::super::test_utils::checkpoint_formatter_with_reasoning;

        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../../sglang-processor/tests/fixtures/parity/shared-jinja.json"
        ))
        .unwrap();
        let formatter =
            sglang_processor::select_chat_formatter(&sglang_processor::ChatFormatterOptions {
                tokenizer_path: TOKENIZER.into(),
                ..Default::default()
            })
            .0
            .unwrap();
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap());
        let state = answering_state(Some((formatter, tokenizer.clone())));

        for case in fixture["cases"].as_array().unwrap() {
            let Some(format) = case["tokenize"].as_object() else {
                continue;
            };
            let mut request = case["request"].clone();
            request.as_object_mut().unwrap().extend(format.clone());
            let state = if let Some(template) = case["chat_template"].as_str() {
                let formatter = checkpoint_formatter_with_reasoning(
                    &fixture["config"],
                    template,
                    case["reasoning_parser"].as_str(),
                );
                answering_state(Some((formatter, tokenizer.clone())))
            } else {
                state.clone()
            };
            let response = post_json(routes().with_state(state), "/v1/tokenize", request).await;
            if let Some(expected) = case["render_fallback"]
                .as_str()
                .filter(|reason| *reason != "input_ids are supplied")
            {
                if expected.contains("tool schema regex") {
                    // Standalone Rust server lacks Python's regex engine; compat
                    // preserves valid Python-only regex requests (200 + exact IDs)
                    // instead of rejecting them, while strict processor & router
                    // still decline them to Python.
                    assert_eq!(response.status(), StatusCode::OK, "{}", case["name"]);
                    if case["error"].is_null() {
                        let body = body_json(response).await;
                        let tokens = body["tokens"].as_array().unwrap();
                        let digest = tokens.iter().fold(Sha256::new(), |digest, id| {
                            digest.chain_update((id.as_u64().unwrap() as u32).to_le_bytes())
                        });
                        assert_eq!(body["count"], case["token_count"], "{}", case["name"]);
                        assert_eq!(
                            format!("{:x}", digest.finalize()),
                            case["token_sha256"],
                            "{}",
                            case["name"]
                        );
                    }
                    continue;
                }
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{}",
                    case["name"]
                );
                let body = body_json(response).await;
                assert!(
                    body["message"].as_str().unwrap().contains(expected),
                    "{}: {body}",
                    case["name"]
                );
                continue;
            }
            if case["error"].is_string() {
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{}",
                    case["name"]
                );
                let body = body_json(response).await;
                assert!(
                    body["message"].as_str().is_some_and(|m| !m.is_empty()),
                    "{}: {body}",
                    case["name"]
                );
                continue;
            }
            assert_eq!(response.status(), StatusCode::OK, "{}", case["name"]);
            let body = body_json(response).await;
            let tokens = body["tokens"].as_array().unwrap();
            let digest = tokens.iter().fold(Sha256::new(), |digest, id| {
                digest.chain_update((id.as_u64().unwrap() as u32).to_le_bytes())
            });
            assert_eq!(body["count"], case["token_count"], "{}", case["name"]);
            assert_eq!(
                format!("{:x}", digest.finalize()),
                case["token_sha256"].as_str().unwrap(),
                "{}",
                case["name"]
            );
        }
    }

    const TOKENIZER: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../sglang-processor/tests/fixtures/tiny-chat",
    );

    #[tokio::test]
    async fn legacy_default_reasoning_prefix_cannot_use_the_compatibility_render() {
        let formatter =
            sglang_processor::select_chat_formatter(&sglang_processor::ChatFormatterOptions {
                tokenizer_path: TOKENIZER.into(),
                chat_template: Some("llama-2".into()),
                reasoning_parser: Some("deepseek-r1".into()),
                ..Default::default()
            })
            .0
            .unwrap();
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap());
        let app = routes().with_state(answering_state(Some((formatter, tokenizer))));
        let response = post_json(
            app,
            "/v1/tokenize",
            json!({"messages":[{"role":"user","content":"red"}]}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(
            body_json(response).await["message"]
                .as_str()
                .unwrap()
                .contains("Python legacy reasoning prefix")
        );
    }

    #[tokio::test]
    async fn parity_tokenize_validates_chat_options_before_rendering_or_using_ids() {
        use super::super::test_utils::checkpoint_formatter_with_options;
        let formatter = checkpoint_formatter_with_options(
            &json!({"model_type":"llama"}),
            "{%- for message in messages -%}{{ message.content }}{%- endfor -%}",
            Default::default(),
        );
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap());
        let app = routes().with_state(answering_state(Some((formatter, tokenizer))));
        for (explicit_format, input_ids) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut body = json!({"messages":[{"role":"user","content":"red"}]});
            if explicit_format {
                body["add_generation_prompt"] = true.into();
            }
            if input_ids {
                body["input_ids"] = json!([2, 3]);
            }
            for (field, invalid) in [
                ("temperature", json!("warm")),
                ("max_tokens", json!("many")),
                ("stream", json!("maybe")),
                (
                    "response_format",
                    json!({"type":"json_schema","json_schema":{"name":"item"}}),
                ),
            ] {
                let mut body = body.clone();
                body[field] = invalid;
                let response = post_json(app.clone(), "/v1/tokenize", body).await;
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{field}, explicit_format={explicit_format}, input_ids={input_ids}"
                );
                let err = body_json(response).await;
                assert!(
                    err["message"].as_str().is_some_and(|m| !m.is_empty()),
                    "{field}: {err}"
                );
            }
            body["temperature"] = "0.5".into();
            body["max_tokens"] = "5".into();
            body["stream"] = "false".into();
            body["response_format"] =
                json!({"type":"json_schema","json_schema":{"name":"item","schema":{}}});
            let response = post_json(app.clone(), "/v1/tokenize", body).await;
            assert_eq!(response.status(), StatusCode::OK);
            if input_ids {
                assert_eq!(body_json(response).await["tokens"], json!([2, 3]));
            }
        }
    }

    #[tokio::test]
    async fn parity_hunyuan_effort_is_resolved_before_admitting_supplied_ids() {
        use super::super::test_utils::checkpoint_formatter_with_options;
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap());
        for legacy in [None, Some("llama-2")] {
            let formatter = checkpoint_formatter_with_options(
                &json!({"model_type":"llama"}),
                "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}",
                sglang_processor::ChatFormatterOptions {
                    chat_template: legacy.map(str::to_owned),
                    reasoning_parser: Some("hunyuan".into()),
                    ..Default::default()
                },
            );
            let app = super::super::routes().with_state(answering_state(Some((
                formatter.clone(),
                tokenizer.clone(),
            ))));
            for path in ["/v1/chat/completions", "/v1/tokenize"] {
                let body = json!({
                    "model":"default","messages":[{"role":"user","content":"red"}],
                    "input_ids":[2,3],"reasoning_effort":"low",
                    "chat_template_kwargs":{"reasoning_effort":"ultra"}
                });
                let response = post_json(app.clone(), path, body.clone()).await;
                assert_eq!(response.status(), StatusCode::OK, "{path} {legacy:?}");
                if path == "/v1/tokenize" {
                    assert_eq!(body_json(response).await["tokens"], json!([2, 3]));
                }
                let mut invalid = body;
                invalid["reasoning_effort"] = "ultra".into();
                invalid["chat_template_kwargs"]["reasoning_effort"] = "low".into();
                let response = post_json(app.clone(), path, invalid).await;
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{path} {legacy:?}"
                );
                assert!(
                    body_json(response)
                        .await
                        .to_string()
                        .contains("Hunyuan reasoning_effort")
                );
            }
        }
    }

    #[tokio::test]
    async fn tokenize_passes_deployment_multimodal_flag_to_legacy_bos() {
        let legacy: Value = serde_json::from_str(include_str!(
            "../../../../../sglang-processor/tests/fixtures/parity/legacy-bos.json"
        ))
        .unwrap();
        let expected_with_bos = legacy["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "legacy_bos")
            .unwrap()["token_ids"]
            .as_array()
            .unwrap();
        let bos_id = legacy["bos_token_id"].as_i64().unwrap();
        assert_eq!(expected_with_bos[0], json!(bos_id));

        let formatter =
            sglang_processor::select_chat_formatter(&sglang_processor::ChatFormatterOptions {
                tokenizer_path: TOKENIZER.into(),
                chat_template: Some("llama-2".into()),
                ..Default::default()
            })
            .0
            .unwrap();
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap());
        let body = json!({"messages":[{"role":"user","content":"red"}]});
        for is_multimodal in [false, true] {
            let mut state = answering_state(Some((formatter.clone(), tokenizer.clone())));
            Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args)
                .model_config
                .is_multimodal = is_multimodal;
            let app = routes().with_state(state);
            let response = post_json(app, "/v1/tokenize", body.clone()).await;
            assert_eq!(response.status(), StatusCode::OK);
            let tokens = body_json(response).await["tokens"].clone();
            if is_multimodal {
                assert_eq!(tokens, json!(&expected_with_bos[1..]));
            } else {
                assert_eq!(tokens, json!(expected_with_bos));
            }
        }
    }

    #[tokio::test]
    async fn tokenize_input_ids_keeps_empty_and_explicit_requests() {
        for explicit in [false, true] {
            let formatter =
                sglang_processor::select_chat_formatter(&sglang_processor::ChatFormatterOptions {
                    tokenizer_path: TOKENIZER.into(),
                    ..Default::default()
                })
                .0
                .unwrap();
            let app = routes().with_state(answering_state(Some((
                formatter,
                Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap()),
            ))));
            for ids in [json!([]), json!([2, 3]), json!([[2], [3]])] {
                let mut request = json!({
                    "messages": [{"role": "user", "content": "red"}],
                    "input_ids": ids,
                });
                if explicit {
                    request["add_generation_prompt"] = false.into();
                }
                let invalid = request.clone();
                let response = post_json(app.clone(), "/v1/tokenize", request).await;
                if ids == json!([[2], [3]]) {
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                    let err = body_json(response).await;
                    assert!(
                        err["message"]
                            .as_str()
                            .is_some_and(|m| m.contains("input_ids")),
                        "{err}"
                    );
                } else {
                    assert_eq!(response.status(), StatusCode::OK);
                    assert_eq!(body_json(response).await["tokens"], ids);
                    let mut invalid = invalid;
                    invalid["thinking"] = json!({"effort": "1.5"});
                    let response = post_json(app.clone(), "/v1/tokenize", invalid).await;
                    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                    let err = body_json(response).await;
                    assert!(
                        err["message"].as_str().is_some_and(|m| !m.is_empty()),
                        "{err}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn tokenize_validates_chat_before_rendering_or_using_ids() {
        let shared: Value = serde_json::from_str(include_str!(
            "../../../../../sglang-processor/tests/fixtures/parity/shared-jinja.json"
        ))
        .unwrap();
        let expected_specials = shared["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "explicit_special_tokens")
            .unwrap()["token_ids"]
            .clone();
        let formatter =
            sglang_processor::select_chat_formatter(&sglang_processor::ChatFormatterOptions {
                tokenizer_path: TOKENIZER.into(),
                ..Default::default()
            })
            .0
            .unwrap();
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap());
        let app = routes().with_state(answering_state(Some((formatter, tokenizer))));
        let request = json!({"messages": [{"role":"user", "content":"red"}]});
        for invalid in [
            json!({"tool_choice":"bogus"}),
            json!({"messages":[{"role":"assistant","content":"red","prefix":"bad"}]}),
            json!({"tools":[{"function":{"name":"ping","parameters":{
                "type":"object","properties":{"answer":{"type":"bogus"}},
            }}}]}),
            json!({"messages":[{"role":"user","content":[{"type":"text"}]}]}),
        ] {
            for (format, input_ids) in [
                (true, json!(null)),
                (false, json!([2, 3])),
                (true, json!([2, 3])),
            ] {
                let mut body = request.clone();
                body.as_object_mut()
                    .unwrap()
                    .extend(invalid.as_object().unwrap().clone());
                if format {
                    body["add_generation_prompt"] = false.into();
                }
                body["input_ids"] = input_ids;
                let response = post_json(app.clone(), "/v1/tokenize", body.clone()).await;
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
                let err = body_json(response).await;
                assert!(
                    err["message"].as_str().is_some_and(|m| !m.is_empty()),
                    "{body}: {err}"
                );
            }
        }
        let response = post_json(
            app.clone(),
            "/v1/tokenize",
            json!({
                "messages": [{"role":"user", "content":"red"}],
                "add_generation_prompt": "false",
                "add_special_tokens": "true",
                "tools":[{"function":{"name":"ping","parameters":{
                    "type":"object","properties":{"answer":{"type":"varchar"}},
                }}}],
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body_json(response).await["tokens"], expected_specials);
    }

    #[tokio::test]
    async fn pretokenized_chat_preserves_media_and_model_validation() {
        let user = json!({"role":"user","content":"red"});
        let root = json!({"role":"root","content":"rules"});
        let image = |detail: &str, modalities: &str| {
            json!({"role":"user","content":[{"type":"image_url","modalities":modalities,
                "image_url":{"url":"image.png","detail":detail}}]})
        };
        for (messages, multimodal, model_type, expected) in [
            (
                json!([{"role":"user","content":[{"type":"text","text":"red","file":"note"}]}]),
                false,
                None,
                StatusCode::OK,
            ),
            (
                json!([{"role":"assistant","tool_calls":[{"function":{"name":"ping","arguments":{"file":"note"}}}]},user]),
                false,
                None,
                StatusCode::OK,
            ),
            (
                json!([image("low", "image")]),
                false,
                None,
                StatusCode::BAD_REQUEST,
            ),
            (json!([image("low", "image")]), true, None, StatusCode::OK),
            (
                json!([image("bogus", "image")]),
                true,
                None,
                StatusCode::BAD_REQUEST,
            ),
            (
                json!([image("low", "bogus")]),
                true,
                None,
                StatusCode::BAD_REQUEST,
            ),
            (
                json!([root, user]),
                true,
                Some("minimax_m3_vl"),
                StatusCode::OK,
            ),
            (
                json!([user, root]),
                true,
                Some("minimax_m3_vl"),
                StatusCode::BAD_REQUEST,
            ),
            (
                json!([root, root, user]),
                true,
                Some("minimax_m3_vl"),
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let mut state = answering_state(None);
            let args = Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args);
            args.model_config.is_multimodal = multimodal;
            args.model_config.model_type = model_type.map(str::to_owned);
            let app = super::super::routes().with_state(state);
            let body = json!({"model":"default","messages":messages,"input_ids":[2,3]});
            for path in ["/v1/tokenize", "/v1/chat/completions"] {
                let response = post_json(app.clone(), path, body.clone()).await;
                assert_eq!(response.status(), expected, "{path}: {body}");
                if expected == StatusCode::BAD_REQUEST {
                    let err = body_json(response).await;
                    let msg = err["message"]
                        .as_str()
                        .or_else(|| err["error"]["message"].as_str())
                        .unwrap_or("");
                    assert!(!msg.is_empty(), "{path}: {err}");
                } else if path == "/v1/tokenize" {
                    assert_eq!(body_json(response).await["tokens"], json!([2, 3]));
                }
            }
        }
    }

    #[tokio::test]
    async fn detokenize_returns_python_response_shape() {
        for path in ["/v1/detokenize", "/detokenize"] {
            let (status, body) = call(path, json!({"tokens": [1, 2]})).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body, json!({"text": "[1, 2] true"}));
        }
        let (_, body) = call(
            "/v1/detokenize",
            json!({"tokens": [[1], []], "skip_special_tokens": false}),
        )
        .await;
        assert_eq!(body, json!({"text": ["[1] false", "[] false"]}));
        let (_, body) = call("/v1/detokenize", json!({"tokens": []})).await;
        assert_eq!(body, json!({"text": ""}));
    }

    /// Bad bodies get Python's flat `ErrorResponse` with a 400.
    #[tokio::test]
    async fn invalid_requests_get_the_flat_python_error() {
        for (path, body) in [
            ("/v1/tokenize", json!({"model": "m"})),
            (
                "/v1/tokenize",
                json!({"prompt": "a", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/tokenize", json!({"prompt": 3})),
            ("/v1/detokenize", json!({"tokens": [1, [2]]})),
            ("/v1/detokenize", json!({})),
        ] {
            let (status, error) = call(path, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(error["object"], "error", "{body}");
            assert_eq!(error["type"], "Bad Request", "{body}");
            assert_eq!(error["code"], 400, "{body}");
            assert!(error["param"].is_null(), "{body}");
        }
        let (status, error) = call("/v1/tokenize", json!({"messages": []})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["type"], "BadRequestError");
    }

    /// A full tokenizer pool is overload, not an internal error: the 503 the
    /// generate routes answer, in this endpoint's flat error body.
    #[tokio::test]
    async fn full_tokenizer_pool_is_a_503() {
        for prompt in [json!("full"), json!(["a", "full"])] {
            let (status, error) = call("/v1/tokenize", json!({"prompt": prompt})).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{prompt}");
            assert_eq!(
                error,
                json!({
                    "object": "error",
                    "message": "to_scheduler channel full",
                    "type": "503",
                    "param": null,
                    "code": 503,
                }),
                "{prompt}"
            );
        }
    }
}
