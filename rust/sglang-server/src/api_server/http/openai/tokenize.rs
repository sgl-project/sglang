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
    TemplateError, ValidatedTokenizeChat, normalize_tokenize_chat_options, parse_chat_input_ids,
    pydantic_bool,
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

fn default_model() -> String {
    "default".into()
}

const INVALID_BODY: &str = "Bad Request";
const BAD_REQUEST: &str = "BadRequestError";
const TEXT_ONLY_MEDIA: &str = "Model only supports text input";
const UNSUPPORTED_MEDIA: &str = "image, audio, video, and file message content is not supported";
const NO_CHAT_TEMPLATE: &str = "this model has no usable chat template";

/// Python's `TokenizeRequest`. Unknown keys are kept for the chat-template
/// path, as its `extra="allow"` does.
#[derive(Deserialize)]
struct TokenizeBody {
    #[serde(default = "default_model")]
    model: String,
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
    error_body(StatusCode::BAD_REQUEST, INVALID_BODY, message)
}

fn bad_request(message: impl Into<String>) -> Response {
    error_body(StatusCode::BAD_REQUEST, BAD_REQUEST, message)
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
        // Chat requests follow Python's `OpenAIServingTokenize._tokenize_chat_request`:
        // supplied `input_ids`, explicit `add_generation_prompt`, or chat-completion rendering.
        (None, Some(messages)) => {
            let mut chat = chat_body(body.model, messages, body.rest);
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
            if let Some(tokens) = input_ids {
                if let Err(message) =
                    validate_tokenize_chat(&state, &chat, body.add_generation_prompt)
                {
                    return bad_request(message);
                }
                if !state.server_args.model_config.is_multimodal
                    && contains_media(&chat["messages"])
                {
                    return bad_request(TEXT_ONLY_MEDIA);
                }
                // Python's chat preprocessing skips the template for supplied IDs.
                return Json(one(tokens)).into_response();
            }
            let rendered = match render_chat_prompt(
                &state,
                chat,
                body.add_generation_prompt,
                body.add_special_tokens,
            ) {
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

/// Build the chat request payload from `TokenizeBody` fields: keeps `model`,
/// `messages`, and extra chat fields while excluding tokenize-only fields
/// (`prompt`, `add_special_tokens`, `add_generation_prompt`).
fn chat_body(model: String, messages: Value, mut fields: Map<String, Value>) -> Value {
    fields.insert("model".into(), Value::String(model));
    fields.insert("messages".into(), messages);
    Value::Object(fields)
}

/// Validate message schema, tools, format mode, and model-level rules before
/// skipping template rendering (supplied `input_ids` or media rejection).
fn validate_tokenize_chat(
    state: &AppState,
    chat: &Value,
    add_generation_prompt: Option<bool>,
) -> Result<(), String> {
    let defaults = &state.server_args.default_chat_template_kwargs;
    if let Some(add_generation_prompt) = add_generation_prompt {
        let Some(formatter) = &state.chat_formatter else {
            return Err(NO_CHAT_TEMPLATE.into());
        };
        match formatter.validate_chat_format(
            chat,
            defaults,
            add_generation_prompt,
            super::template::STANDALONE_PREPARE_OPTIONS,
        ) {
            // Compat-fallback templates (e.g. unported HF Jinja templates)
            // are still valid Jinja templates; callers without rendering skip them.
            Err(TemplateError::NeedsRenderFallback { .. }) => {}
            Err(error) => return Err(error.to_string()),
            Ok(()) => {}
        }
    } else {
        ChatFormatter::validate_chat_input(
            chat,
            defaults,
            super::template::STANDALONE_PREPARE_OPTIONS,
        )
        .map_err(|error| error.to_string())?;
    }
    ChatFormatter::validate_pretokenized_chat(
        state.chat_formatter.as_ref(),
        chat,
        state.server_args.model_config.model_type.as_deref(),
        &state.server_args.default_chat_template_kwargs,
    )
    .map_err(|error| error.to_string())
}

/// Validate and render a chat-tokenize payload in default chat mode or explicit
/// `add_generation_prompt` mode, rejecting media after validation and falling
/// back to typed compatibility rendering only when the strict formatter declines.
fn render_chat_prompt(
    state: &AppState,
    chat: Value,
    add_generation_prompt: Option<bool>,
    add_special_tokens: Option<bool>,
) -> Result<RenderedChat, (&'static str, String)> {
    if contains_media(&chat["messages"]) {
        validate_tokenize_chat(state, &chat, add_generation_prompt)
            .map_err(|message| (BAD_REQUEST, message))?;
        return Err((BAD_REQUEST, UNSUPPORTED_MEDIA.into()));
    }
    let render_err = |error| (BAD_REQUEST, format!("chat template render failed: {error}"));
    let defaults = &state.server_args.default_chat_template_kwargs;
    match add_generation_prompt {
        Some(add_generation_prompt) => {
            let Some(formatter) = &state.chat_formatter else {
                return Err((BAD_REQUEST, NO_CHAT_TEMPLATE.into()));
            };
            let add_special = add_special_tokens.unwrap_or(false);
            render_chat_or_compat(
                formatter,
                &chat,
                || {
                    formatter.prepare_chat_format(
                        &chat,
                        defaults,
                        add_generation_prompt,
                        add_special,
                        super::template::STANDALONE_PREPARE_OPTIONS,
                    )
                },
                |typed| {
                    formatter.prepare_chat_format_compat(
                        typed,
                        &chat,
                        defaults,
                        add_generation_prompt,
                        add_special,
                    )
                },
                render_err,
            )
        }
        None => {
            let chat = ValidatedTokenizeChat::new(
                chat,
                defaults,
                super::template::STANDALONE_PREPARE_OPTIONS,
            )
            .map_err(|error| (BAD_REQUEST, error.to_string()))?;
            let Some(formatter) = &state.chat_formatter else {
                return Err((BAD_REQUEST, NO_CHAT_TEMPLATE.into()));
            };
            let is_multimodal = state.server_args.model_config.is_multimodal;
            render_chat_or_compat(
                formatter,
                chat.body(),
                || chat.prepare(formatter, defaults, is_multimodal),
                |typed| chat.prepare_compat(formatter, typed, defaults, is_multimodal),
                render_err,
            )
        }
    }
}

fn render_chat_or_compat(
    formatter: &ChatFormatter,
    body: &Value,
    prepare: impl FnOnce() -> Result<RenderedChat, TemplateError>,
    compat: impl FnOnce(
        &sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest,
    ) -> Result<RenderedChat, TemplateError>,
    render_err: impl Fn(TemplateError) -> (&'static str, String),
) -> Result<RenderedChat, (&'static str, String)> {
    super::template::render_or_compat(
        formatter,
        false,
        prepare,
        || {
            super::template::reject_compat_non_system_message_tools(body).map_err(&render_err)?;
            let typed = ChatRequest::from_fields(body)
                .map_err(|error| (INVALID_BODY, error.to_string()))?;
            compat(&typed.request).map_err(&render_err)
        },
        &render_err,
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

    use super::super::host_parity as reference;
    use super::super::test_utils::{
        body_json, checkpoint_formatter, checkpoint_formatter_with_options, intake_core_handle,
        post_json,
    };
    use super::*;
    use crate::message::config::ServerArgs;
    use crate::message::request::{RequestKind, TokenizeInput};
    use crate::message::response::ResponseItem;
    use crate::tokenizer_manager::wiring::TmEvent;

    const TOKENIZER: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../sglang-processor/tests/fixtures/tiny-chat",
    );

    fn tiny_tokenizer() -> Arc<sglang_processor::DynamoTokenizer> {
        Arc::new(sglang_processor::DynamoTokenizer::load(TOKENIZER, None).unwrap())
    }

    fn tiny_formatter(
        chat_template: Option<&str>,
        reasoning_parser: Option<&str>,
    ) -> ChatFormatter {
        sglang_processor::select_chat_formatter(&sglang_processor::ChatFormatterOptions {
            tokenizer_path: TOKENIZER.into(),
            chat_template: chat_template.map(str::to_owned),
            reasoning_parser: reasoning_parser.map(str::to_owned),
            ..Default::default()
        })
        .0
        .unwrap()
    }

    fn app_with_formatter(formatter: ChatFormatter) -> Router {
        routes().with_state(answering_state(Some((formatter, tiny_tokenizer()))))
    }

    fn app_with_config(
        formatter: ChatFormatter,
        configure: impl FnOnce(&mut ServerArgs),
    ) -> Router {
        let mut state = answering_state(Some((formatter, tiny_tokenizer())));
        configure(Arc::make_mut(
            &mut Arc::get_mut(&mut state).unwrap().server_args,
        ));
        routes().with_state(state)
    }

    async fn assert_tokenize_ok(app: &Router, body: Value) -> Value {
        let response = post_json(app.clone(), "/v1/tokenize", body.clone()).await;
        assert_eq!(response.status(), StatusCode::OK, "{body}");
        body_json(response).await
    }

    async fn assert_tokenize_error(app: &Router, body: Value, expected_substr: &str) -> Value {
        let response = post_json(app.clone(), "/v1/tokenize", body.clone()).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{body}");
        let err = body_json(response).await;
        assert!(
            err["message"]
                .as_str()
                .is_some_and(|m| m.contains(expected_substr)),
            "{body}: expected {expected_substr:?} in {err}"
        );
        err
    }

    fn tokens_u32(body: &Value) -> Vec<u32> {
        body["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() as u32)
            .collect()
    }

    /// A core whose runtime answers tokenize with `[0?, len(word)...]` (the 0
    /// standing in for an auto-added BOS) and detokenize with a description
    /// of what it was asked, so the tests see exactly what reached it.
    fn answering_state(
        chat_fixture: Option<(
            sglang_processor::ChatFormatter,
            Arc<sglang_processor::DynamoTokenizer>,
        )>,
    ) -> Arc<AppState> {
        answering_state_with_capture(chat_fixture, None)
    }

    fn answering_state_with_capture(
        chat_fixture: Option<(
            sglang_processor::ChatFormatter,
            Arc<sglang_processor::DynamoTokenizer>,
        )>,
        generated_ids: Option<flume::Sender<Vec<i64>>>,
    ) -> Arc<AppState> {
        let (formatter, tokenizer) = chat_fixture.unzip();
        let server_args = Arc::new(ServerArgs {
            tokenizer_model_max_length: 131072,
            ..Default::default()
        });
        let (core, intake_rx) = intake_core_handle(&server_args);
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
                        assert_ne!(
                            generate
                                .input_ids
                                .as_ref()
                                .is_some_and(|ids| !ids.is_empty()),
                            generate.chat_prompt.is_some()
                        );
                        if let Some(tx) = &generated_ids {
                            let ids = if let Some(chat) = &generate.chat_prompt {
                                chat.encode(tokenizer.as_ref().unwrap().as_ref())
                                    .unwrap()
                                    .into_iter()
                                    .map(i64::from)
                                    .collect()
                            } else {
                                generate.input_ids.clone().unwrap_or_default()
                            };
                            let _ = tx.send(ids);
                        }
                        super::super::test_utils::chunk(request.rid.as_str(), "ok", true)
                    }
                    _ => panic!("unexpected request kind"),
                };
                request.sink.try_send(item).unwrap();
            }
        });
        Arc::new(AppState {
            core,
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
        let fixture = reference::fixture("shared-jinja");
        let tokenizer = tiny_tokenizer();
        let state = answering_state(Some((tiny_formatter(None, None), tokenizer.clone())));

        let mut seen_uppercase_system = false;
        for case in fixture["cases"].as_array().unwrap() {
            let Some(format) = case["tokenize"].as_object() else {
                continue;
            };
            if case["name"] == "uppercase_system" {
                seen_uppercase_system = true;
            }
            let mut request = case["request"].clone();
            request.as_object_mut().unwrap().extend(format.clone());
            let state = if case.get("chat_template").is_some()
                || case.get("model_type").is_some()
                || case.get("reasoning_parser").is_some()
            {
                let mut config = fixture["config"].clone();
                if let Some(model_type) = case.get("model_type") {
                    config["model_type"] = model_type.clone();
                }
                let template = case["chat_template"]
                    .as_str()
                    .unwrap_or_else(|| fixture["chat_template"].as_str().unwrap());
                let formatter = checkpoint_formatter_with_options(
                    &config,
                    template,
                    sglang_processor::ChatFormatterOptions {
                        reasoning_parser: case["reasoning_parser"].as_str().map(str::to_owned),
                        ..Default::default()
                    },
                );
                answering_state(Some((formatter, tokenizer.clone())))
            } else {
                state.clone()
            };
            let app = routes().with_state(state);
            if let Some(expected) = case["render_fallback"]
                .as_str()
                .filter(|reason| *reason != "input_ids are supplied")
            {
                if expected.contains("tool schema regex") {
                    // `STANDALONE_PREPARE_OPTIONS` admits regex schemas directly on
                    // the strict path because the standalone server has no Python fallback.
                    let body = assert_tokenize_ok(&app, request).await;
                    if case["error"].is_null() {
                        reference::assert_ids(&tokens_u32(&body), case);
                    }
                    continue;
                }
                assert_tokenize_error(&app, request, expected).await;
                continue;
            }
            if case["error"].is_string() {
                let expected = match case["name"].as_str().unwrap() {
                    "hf_continue_conflict" => "continue_final_message is incompatible",
                    "top_level_continue_conflict" => {
                        "continue_final_message needs add_generation_prompt"
                    }
                    "bad_role" | "invalid_phase" | "invalid_tool_call_id" => {
                        "invalid chat message at index 0"
                    }
                    "reserved_messages" => "chat_template_kwargs.messages",
                    "invalid_documents" => "documents",
                    "invalid_root_effort" => "reasoning effort must be in",
                    "required_no_tools" => "Tools cannot be empty",
                    "invalid-return-mask" | "render-check-llama-2-mask" => {
                        "return_sampling_mask requires return_meta_info=true"
                    }
                    "render-check-llama-2-flat" => {
                        "return_flat_raw_sampling_mask requires return_meta_info=true"
                    }
                    "gpt_oss_tokenize_kwargs_none_allowed" => {
                        "Harmony does not support reasoning effort none"
                    }
                    "tokenize_named_choice_invalid_second_tool"
                    | "tokenize_none_choice_invalid_second_tool" => {
                        "Tool 1 function has invalid 'parameters' schema"
                    }
                    other => panic!("add expected error substring for shared-jinja case {other}"),
                };
                assert_tokenize_error(&app, request, expected).await;
                continue;
            }
            let body = assert_tokenize_ok(&app, request).await;
            reference::assert_ids(&tokens_u32(&body), case);
        }

        assert!(
            seen_uppercase_system,
            "shared-jinja must cover uppercase_system"
        );
    }

    /// `/v1/tokenize` and `/v1/chat/completions` accept the same chat inputs
    /// and encode exact identical token-ID sequences across supported templates
    /// (custom mixed-case Jinja, default Jinja with assistant generation prompt
    /// and multi-turn continuation, and legacy BOS).
    #[tokio::test]
    async fn tokenize_takes_what_chat_takes() {
        let fixture = reference::fixture("shared-jinja");
        let legacy = reference::fixture("legacy-bos");
        let upper_case = reference::case(&fixture, "uppercase_system");
        let verbatim_case = reference::case(&fixture, "checkpoint_verbatim");
        let continuation_case = reference::case(&fixture, "text_parts_continuation");
        let legacy_case = reference::case(&legacy, "legacy_bos");
        let tokenizer = tiny_tokenizer();

        let assert_chat_tokenize_parity = |formatter: ChatFormatter,
                                           requests: Vec<(
            serde_json::Value,
            Option<serde_json::Value>,
        )>| {
            let tokenizer = tokenizer.clone();
            async move {
                let (chat_tx, chat_rx) = flume::unbounded();
                let state =
                    answering_state_with_capture(Some((formatter, tokenizer)), Some(chat_tx));
                let app = super::super::routes().with_state(state);
                for (request, expected_ids) in requests {
                    let tok_ids = assert_tokenize_ok(&app, request.clone()).await["tokens"].clone();
                    assert!(!tok_ids.as_array().unwrap().is_empty(), "{request}");

                    let mut chat_req = request.clone();
                    chat_req
                        .as_object_mut()
                        .unwrap()
                        .entry("model")
                        .or_insert_with(|| json!("model"));
                    let chat_resp = post_json(app.clone(), "/v1/chat/completions", chat_req).await;
                    assert_eq!(chat_resp.status(), StatusCode::OK, "{request}");
                    let chat_ids = chat_rx.try_recv().unwrap();
                    assert_eq!(tok_ids, json!(chat_ids), "{request}");
                    if let Some(expected) = expected_ids {
                        assert_eq!(tok_ids, expected, "{request}");
                    }
                }
            }
        };

        // Custom mixed-case Jinja, default Jinja + continuation, and legacy BOS.
        assert_chat_tokenize_parity(
            checkpoint_formatter(&fixture["config"], upper_case["chat_template"].as_str().unwrap()),
            vec![
                (
                    json!({"messages": [{"role": "System", "content": "Be brief."}, {"role": "ASSISTANT", "content": "ok"}, {"role": "user", "content": "hi"}]}),
                    None,
                ),
                (upper_case["request"].clone(), Some(upper_case["token_ids"].clone())),
            ],
        )
        .await;
        assert_chat_tokenize_parity(
            tiny_formatter(None, None),
            vec![
                (
                    verbatim_case["request"].clone(),
                    Some(verbatim_case["token_ids"].clone()),
                ),
                (
                    continuation_case["request"].clone(),
                    Some(continuation_case["token_ids"].clone()),
                ),
            ],
        )
        .await;
        assert_chat_tokenize_parity(
            tiny_formatter(Some("llama-2"), None),
            vec![(
                legacy_case["request"].clone(),
                Some(legacy_case["token_ids"].clone()),
            )],
        )
        .await;
    }

    #[tokio::test]
    async fn tokenize_validates_options_booleans_model_and_effort() {
        let shared = reference::fixture("shared-jinja");
        let expected_specials =
            reference::case(&shared, "explicit_special_tokens")["token_ids"].clone();
        let jinja_app = app_with_formatter(tiny_formatter(None, None));
        let legacy_app = app_with_formatter(tiny_formatter(Some("llama-2"), None));
        let user = json!([{"role": "user", "content": "red"}]);

        // Chat options & tool schemas validate on both raw and `input_ids` paths.
        for (invalid, expected_err) in [
            (
                json!({"temperature": "warm"}),
                "temperature must be a finite, nonnegative number",
            ),
            (
                json!({"tools": [{"function": {"name": "ping", "parameters": {"type": "object", "properties": {"answer": {"type": "bogus"}}}}}]}),
                "Tool 0 function has invalid 'parameters' schema",
            ),
        ] {
            for input_ids in [None, Some(json!([2, 3]))] {
                let mut body = json!({"messages": user});
                body.as_object_mut()
                    .unwrap()
                    .extend(invalid.as_object().unwrap().clone());
                if let Some(ids) = input_ids {
                    body["input_ids"] = ids;
                }
                assert_tokenize_error(&jinja_app, body, expected_err).await;
            }
        }

        // String-coerced options/booleans and non-standard schema types succeed.
        let ok = assert_tokenize_ok(
            &jinja_app,
            json!({
                "messages": user,
                "temperature": "0.5",
                "max_tokens": "5",
                "stream": "false",
                "response_format": {"type": "json_schema", "json_schema": {"name": "item", "schema": {}}},
                "add_generation_prompt": "false",
                "add_special_tokens": "true",
                "tools": [{"function": {"name": "ping", "parameters": {"type": "object", "properties": {"answer": {"type": "varchar"}}}}}],
            }),
        )
        .await;
        assert_eq!(ok["tokens"], expected_specials);

        // `model` rejects non-strings (`INVALID_BODY`); string succeeds.
        for body in [
            json!({"prompt": "hi", "model": null}),
            json!({"messages": user, "model": 123}),
        ] {
            assert_eq!(
                assert_tokenize_error(&jinja_app, body, "expected a string").await["type"],
                INVALID_BODY
            );
        }
        assert_eq!(
            assert_tokenize_ok(
                &jinja_app,
                json!({"model": "custom", "messages": user, "input_ids": [2, 3]}),
            )
            .await["tokens"],
            json!([2, 3])
        );

        // `add_special_tokens` rejects null; `add_generation_prompt: null` acts as omitted;
        // explicit bool on legacy fails with `BAD_REQUEST`.
        assert_eq!(
            assert_tokenize_error(
                &jinja_app,
                json!({"prompt": "red", "add_special_tokens": null}),
                "expected a boolean"
            )
            .await["type"],
            INVALID_BODY
        );
        let omitted = assert_tokenize_ok(&legacy_app, json!({"messages": user})).await;
        let explicit_null = assert_tokenize_ok(
            &legacy_app,
            json!({"messages": user, "add_generation_prompt": null}),
        )
        .await;
        assert_eq!(explicit_null["tokens"], omitted["tokens"]);
        assert_eq!(
            assert_tokenize_error(
                &legacy_app,
                json!({"messages": user, "add_generation_prompt": true}),
                "add_generation_prompt is supported only with a Jinja chat template"
            )
            .await["type"],
            BAD_REQUEST
        );

        let default_app = routes().with_state(answering_state(None));
        assert_eq!(
            assert_tokenize_error(
                &default_app,
                json!({"messages": user, "reasoning_effort": "bogus"}),
                "invalid reasoning effort: \"bogus\""
            )
            .await["type"],
            INVALID_BODY
        );
    }

    #[tokio::test]
    async fn tokenize_pretokenized_and_media_validation() {
        // Legacy BOS honors `model_config.is_multimodal`.
        let legacy = reference::fixture("legacy-bos");
        let expected_with_bos = reference::case(&legacy, "legacy_bos")["token_ids"]
            .as_array()
            .unwrap();
        let legacy_fmt = tiny_formatter(Some("llama-2"), None);
        for is_multimodal in [false, true] {
            let app = app_with_config(legacy_fmt.clone(), |args| {
                args.model_config.is_multimodal = is_multimodal
            });
            let tokens = assert_tokenize_ok(
                &app,
                json!({"messages": [{"role": "user", "content": "red"}]}),
            )
            .await["tokens"]
                .clone();
            assert_eq!(
                tokens,
                if is_multimodal {
                    json!(&expected_with_bos[1..])
                } else {
                    json!(expected_with_bos)
                }
            );
        }

        // Empty/valid/nested `input_ids` and model-level effort validation on supplied `input_ids`.
        let jinja_app = app_with_formatter(tiny_formatter(None, None));
        assert_eq!(
            assert_tokenize_ok(
                &jinja_app,
                json!({"messages": [{"role": "user", "content": "red"}], "input_ids": []})
            )
            .await["tokens"],
            json!([])
        );
        assert_tokenize_error(
            &jinja_app,
            json!({"messages": [{"role": "user", "content": "red"}], "input_ids": [[2], [3]]}),
            "input_ids",
        )
        .await;

        let tokenizer = tiny_tokenizer();
        let gpt_oss_fmt = checkpoint_formatter_with_options(
            &json!({"model_type": "gpt_oss"}),
            "{{ reasoning_effort }}",
            sglang_processor::ChatFormatterOptions::default(),
        );
        let gpt_oss_app =
            super::super::routes().with_state(answering_state(Some((gpt_oss_fmt, tokenizer))));
        for path in ["/v1/chat/completions", "/v1/tokenize"] {
            let mut body = json!({"model": "default", "messages": [{"role": "user", "content": "red"}], "input_ids": [2, 3], "chat_template_kwargs": {"reasoning_effort": "low"}});
            assert_eq!(
                post_json(gpt_oss_app.clone(), path, body.clone())
                    .await
                    .status(),
                StatusCode::OK
            );
            body["chat_template_kwargs"]["reasoning_effort"] = "none".into();
            let resp = post_json(gpt_oss_app.clone(), path, body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            assert!(
                body_json(resp)
                    .await
                    .to_string()
                    .contains("Harmony does not support reasoning effort none")
            );
        }

        // Pretokenized `input_ids` enforces media & MiniMax-M3 rules on both routes.
        let user = json!({"role": "user", "content": "red"});
        let root = json!({"role": "root", "content": "rules"});
        let image = |detail: &str| json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image.png", "detail": detail}}]});
        for (messages, multimodal, model_type, expected_errors) in [
            (
                json!([image("low")]),
                false,
                None,
                Some((TEXT_ONLY_MEDIA, UNSUPPORTED_MEDIA)),
            ),
            (json!([image("low")]), true, None, None),
            (
                json!([image("bogus")]),
                true,
                None,
                Some((
                    "invalid chat message at index 0",
                    "invalid chat message at index 0",
                )),
            ),
            (
                json!([user, root]),
                true,
                Some("minimax_m3_vl"),
                Some((
                    "root message must be the first",
                    "root message must be the first",
                )),
            ),
        ] {
            let mut state = answering_state(None);
            let args = Arc::make_mut(&mut Arc::get_mut(&mut state).unwrap().server_args);
            args.model_config.is_multimodal = multimodal;
            args.model_config.model_type = model_type.map(str::to_owned);
            let app = super::super::routes().with_state(state);
            let body = json!({"model": "default", "messages": messages, "input_ids": [2, 3]});
            for path in ["/v1/tokenize", "/v1/chat/completions"] {
                let resp = post_json(app.clone(), path, body.clone()).await;
                if let Some((tok_err, chat_err)) = expected_errors {
                    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
                    let err = body_json(resp).await;
                    let msg = err["message"]
                        .as_str()
                        .or_else(|| err["error"]["message"].as_str())
                        .unwrap_or("");
                    assert!(
                        msg.contains(if path == "/v1/tokenize" {
                            tok_err
                        } else {
                            chat_err
                        }),
                        "{err}"
                    );
                } else {
                    assert_eq!(resp.status(), StatusCode::OK);
                }
            }
        }

        // Non-`input_ids` `/v1/tokenize` rejects media on VL and validates messages before media on text-only.
        let strict_fmt = checkpoint_formatter(
            &json!({"model_type": "llama"}),
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}",
        );
        let img = json!({"type": "image_url", "image_url": {"url": "http://example.com/a.png"}});
        let file = json!({"type": "file", "file": {"file_id": "file-1"}});
        let vl_app = app_with_config(strict_fmt.clone(), |args| {
            args.model_config.is_multimodal = true
        });
        for (part, expected) in [
            (img.clone(), UNSUPPORTED_MEDIA),
            (file, "invalid chat message at index 0"),
        ] {
            assert_eq!(
                assert_tokenize_error(
                    &vl_app,
                    json!({"messages": [{"role": "user", "content": [part]}]}),
                    expected,
                )
                .await["type"],
                BAD_REQUEST
            );
        }
        let m3_app = app_with_config(strict_fmt, |args| {
            args.model_config.is_multimodal = false;
            args.model_config.model_type = Some("minimax_m3_vl".into());
        });
        assert_tokenize_error(
            &m3_app,
            json!({"messages": [{"role": "user", "content": [img]}, root], "add_generation_prompt": false}),
            "root message must be the first",
        )
        .await;
    }

    #[tokio::test]
    async fn tokenize_compat_fallback_and_formatter_guards() {
        use sglang_processor::TextTokenizer;

        let compat_fmt = checkpoint_formatter(
            &json!({"model_type": "llama"}),
            "{% if reasoning_effort %}[THINK]{% endif %}{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}",
        );
        let tokenizer = tiny_tokenizer();
        let app = routes().with_state(answering_state(Some((compat_fmt, tokenizer.clone()))));
        let encode = |text: &str, special: bool| -> Value {
            json!(
                tokenizer
                    .encode(text, special)
                    .unwrap()
                    .into_iter()
                    .map(i64::from)
                    .collect::<Vec<_>>()
            )
        };

        // Default and explicit compat fallback honor `add_generation_prompt` / `add_special_tokens`.
        for (add_gen, add_special, text) in [
            (false, false, "<user>red<assistant>partial"),
            (false, true, "<user>red<assistant>partial"),
            (true, false, "<user>red<assistant>partial<assistant>"),
        ] {
            let ok = assert_tokenize_ok(
                &app,
                json!({"messages": [{"role": "user", "content": "red"}, {"role": "assistant", "content": "partial"}], "add_generation_prompt": add_gen, "add_special_tokens": add_special}),
            )
            .await;
            assert_eq!(ok["tokens"], encode(text, add_special));
        }

        // Compat rejects unknown roles (`INVALID_BODY`) and non-system message-level tools.
        assert_eq!(
            assert_tokenize_error(
                &app,
                json!({"messages": [{"role": "latest_reminder", "content": "red"}]}),
                "unknown variant `latest_reminder`"
            )
            .await["type"],
            INVALID_BODY
        );
        assert_tokenize_error(
            &app,
            json!({"messages": [{"role": "developer", "content": "be brief", "tools": [{"type": "function", "function": {"name": "ping"}}]}, {"role": "user", "content": "red"}], "add_generation_prompt": true}),
            "non-system message-level tools",
        )
        .await;

        // Native `KimiK3` refuses compat fallback.
        let kimi_app = app_with_formatter(ChatFormatter::KimiK3);
        assert_eq!(
            assert_tokenize_error(&kimi_app, json!({"messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"padding": true}}), "Kimi K3 tokenizer arguments").await["type"],
            BAD_REQUEST
        );

        // Missing `chat_formatter` returns `NO_CHAT_TEMPLATE` except default-mode `input_ids`.
        let mut no_fmt_state = answering_state(None);
        Arc::get_mut(&mut no_fmt_state).unwrap().chat_formatter = None;
        let no_fmt_app = routes().with_state(no_fmt_state);
        let user = json!([{"role": "user", "content": "red"}]);
        for body in [
            json!({"messages": user}),
            json!({"messages": user, "add_generation_prompt": false, "input_ids": [2, 3]}),
        ] {
            assert_eq!(
                assert_tokenize_error(&no_fmt_app, body, NO_CHAT_TEMPLATE).await["message"],
                NO_CHAT_TEMPLATE
            );
        }
        assert_eq!(
            assert_tokenize_ok(&no_fmt_app, json!({"messages": user, "input_ids": [2, 3]})).await["tokens"],
            json!([2, 3])
        );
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
        for (path, body, expected_msg) in [
            (
                "/v1/tokenize",
                json!({"model": "m"}),
                "Exactly one of 'prompt' or 'messages' must be provided.",
            ),
            (
                "/v1/tokenize",
                json!({"prompt": "a", "messages": [{"role": "user", "content": "hi"}]}),
                "Exactly one of 'prompt' or 'messages' must be provided.",
            ),
            (
                "/v1/tokenize",
                json!({"prompt": 3}),
                "data did not match any variant of untagged enum OneOrMany",
            ),
            (
                "/v1/detokenize",
                json!({"tokens": [1, [2]]}),
                "data did not match any variant of untagged enum OneOrMany",
            ),
            ("/v1/detokenize", json!({}), "missing field `tokens`"),
        ] {
            let (status, error) = call(path, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(error["object"], "error", "{body}");
            assert_eq!(error["type"], "Bad Request", "{body}");
            assert_eq!(error["code"], 400, "{body}");
            assert!(error["param"].is_null(), "{body}");
            assert!(
                error["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(expected_msg)),
                "{body}: expected {expected_msg:?} in {error}"
            );
        }
        let (status, error) = call("/v1/tokenize", json!({"messages": []})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["object"], "error");
        assert_eq!(error["type"], "BadRequestError");
        assert_eq!(error["code"], 400);
        assert!(error["param"].is_null());
        assert_eq!(
            error["message"],
            "invalid chat template: messages must be a nonempty array"
        );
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
